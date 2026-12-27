"""Tune symptom-set retrieval and blend it with the original recommender."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_data, load_name_vectors, split_train, write_submission
from recommend import SymptomMLP, macro_f1, multi_hot, predict, rank, retrieve, train


def group_records(x, y):
    """Keep every label in identical symptom sets, including frequent sets."""
    patterns, group, counts = torch.unique(x, dim=0, return_inverse=True, return_counts=True)
    labels = torch.zeros((len(patterns), y.shape[1]))
    labels.index_add_(0, group, y * (10 / (5 + y.sum(dim=1, keepdim=True))))
    return patterns, counts, labels / counts[:, None]


def grouped_candidates(x, y, queries, semantic, configurations=None):
    patterns, counts, target = group_records(x, y)
    queries, query_ids = torch.unique(queries, dim=0, return_inverse=True)
    idf = (1 + len(x) / (1 + x.sum(dim=0))).log()
    weighted = patterns * idf.sqrt()
    query_weighted = queries * idf.sqrt()
    overlap = query_weighted @ weighted.T
    query_size = query_weighted.square().sum(dim=1)
    pattern_size = weighted.square().sum(dim=1)
    union = query_size[:, None] + pattern_size - overlap
    jaccard = (overlap / union).clamp(0, 1)
    exact = jaccard > 1 - 1e-6
    exact_index = exact.int().argmax(dim=1)
    exact_count = counts[exact_index] * exact.any(dim=1)
    exact_target = target[exact_index]
    prior = (counts.float() @ target) / counts.sum()

    # Estimate symptom similarity from the herb profiles seen in the fit set.
    symptom_counts = patterns.T @ counts.float()
    per_symptom = (patterns.T @ (target * counts[:, None]) + 6 * prior) / (symptom_counts[:, None] + 6)
    profile = (per_symptom - prior) / prior.clamp_min(0.001).sqrt()

    def cosine_blend(vectors):
        query_vectors = F.normalize(query_weighted @ vectors)
        reference_vectors = F.normalize(weighted @ vectors)
        soft = (query_vectors @ reference_vectors.T).clamp(0, 1)
        return 0.60 * jaccard + 0.40 * soft

    if configurations is None:
        configurations = [
            (geometry, power, shrinkage)
            for geometry in ('jaccard', 'bge', 'herb_profile')
            for power in (4, 10, 20)
            for shrinkage in (0.5, 2, 8, 25)
        ]
    geometries = {
        'jaccard': lambda: jaccard,
        'bge': lambda: cosine_blend(semantic),
        'herb_profile': lambda: cosine_blend(profile),
    }
    for geometry in dict.fromkeys(row[0] for row in configurations):
        similarity = geometries[geometry]().masked_fill(exact, 0)
        # A stable sort resolves equal similarities by the canonical pattern order.
        neighbors = similarity.argsort(dim=1, descending=True, stable=True)[:, :64]
        top = similarity.gather(1, neighbors)
        for power in dict.fromkeys(row[1] for row in configurations if row[0] == geometry):
            relative = top / top[:, :1].clamp_min(1e-8)
            weights = relative.pow(power) * counts[neighbors].sqrt()
            lookup = torch.zeros_like(similarity).scatter_(1, neighbors, weights)
            # Include the global prior when little or no symptom evidence is shared.
            prior_weight = 0.5 + 4 * (1 - top[:, :1])
            fallback = (lookup @ target + prior_weight * prior) / (weights.sum(dim=1, keepdim=True) + prior_weight)
            for key in (row for row in configurations if row[:2] == (geometry, power)):
                fraction = (exact_count / (exact_count + key[2]))[:, None]
                yield key, (fraction * exact_target + (1 - fraction) * fallback)[query_ids].numpy()


class CrossRidge:
    """Learn independent coefficients for symptoms and frequent symptom pairs."""

    def __init__(self, x, y, context=False):
        cooccurrence = x.T @ x
        self.left, self.right = torch.where(cooccurrence.triu(diagonal=1) >= 6)
        self.context = context
        self.main_size = x.shape[1] + 1
        self.pair_end = self.main_size + len(self.left)
        design = self.design(x)
        row_weights = 10 / (5 + y.sum(dim=1, keepdim=True))
        weighted = design * row_weights
        self.gram = design.T @ weighted
        self.rhs = weighted.T @ y

    def design(self, x):
        pairs = x[:, self.left] * x[:, self.right]
        blocks = [torch.ones_like(x[:, :1]), x, pairs]
        if self.context:
            blocks.append(x * (x.sum(dim=1, keepdim=True) > 1))
        return torch.cat(blocks, dim=1)

    def score(self, design, penalty, interactions, context):
        columns = torch.arange(self.pair_end if interactions else self.main_size)
        if context:
            columns = torch.cat((columns, torch.arange(self.pair_end, len(self.gram))))
        gram = self.gram[columns[:, None], columns]
        regularization = gram.diagonal()
        regularization[1:self.main_size].add_(penalty)
        regularization[self.main_size:].add_(4 * penalty)
        coefficients = torch.linalg.solve(gram, self.rhs[columns])
        return (design[:, columns] @ coefficients).clamp_min(0).numpy()


def tune_cross(x, y, query, ids, labels, reference, context_cross):
    model = CrossRidge(x, y, context_cross)
    design = model.design(query)
    tuning = []
    for penalty in (1, 4, 16, 64):
        for context in (False, True) if context_cross else (False,):
            for interactions in (False, True):
                scores = model.score(design, penalty, interactions, context)
                for weight in (0.20, 0.40, 0.60, 1):
                    blend = (1 - weight) * reference + weight * scores
                    tuning.append({
                        'f1_at_5': macro_f1(blend, ids, labels), 'weight': weight,
                        'penalty': penalty, 'interactions': interactions, 'context': context,
                    })
    return model, tuning


def apply_cross(model, query, reference, config):
    scores = model.score(model.design(query), config['penalty'], config['interactions'], config['context'])
    weight = config['weight']
    return (1 - weight) * reference + weight * scores


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    seed = 2026
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    vectors = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    fit_and_select, audit_ids = split_train(labels, 0.10, seed)
    fit_ids, select_ids = split_train(fit_and_select, 1 / 9, seed + 1)

    def encode(ids):
        return multi_hot([features[uid] for uid in ids], len(symptoms))

    def targets(ids):
        return multi_hot([labels[uid] for uid in ids], len(herbs))

    fit_x, select_x, audit_x = [encode(ids) for ids in (fit_ids, select_ids, audit_ids)]
    fit_y, select_y = targets(fit_ids), targets(select_ids)
    torch.manual_seed(seed)
    model = SymptomMLP(vectors, len(herbs))
    history, best_epoch = train(model, fit_x, fit_y, select_x, select_y, 40, seed, 0.001, True)
    select_reference = 0.30 * predict(model, select_x) + 0.70 * retrieve(fit_x, fit_y, select_x)
    trials = []
    for key, scores in grouped_candidates(fit_x, fit_y, select_x, vectors):
        f1 = macro_f1(scores, select_ids, labels)
        trials.append((f1, key))
    # Tune the blend for the strongest standalone variants on the selection set.
    finalists = [key for _, key in sorted(trials, reverse=True)[:8]]
    reference_f1 = macro_f1(select_reference, select_ids, labels)
    blend_trials = [(reference_f1, None, 0)]
    for key, scores in grouped_candidates(fit_x, fit_y, select_x, vectors, finalists):
        for weight in (0.25, 0.50, 0.75, 1.0):
            blend = (1 - weight) * select_reference + weight * scores
            blend_trials.append((macro_f1(blend, select_ids, labels), key, weight))
    selection_f1, key, weight = max(blend_trials, key=lambda row: row[0])
    print(f'selection: {reference_f1:.6f} -> {selection_f1:.6f}; {key}, weight={weight}', flush=True)

    def blend(x, y, queries, reference):
        if key is None:
            return reference
        _, scores = next(grouped_candidates(x, y, queries, vectors, [key]))
        return (1 - weight) * reference + weight * scores

    audit_reference = 0.30 * predict(model, audit_x) + 0.70 * retrieve(fit_x, fit_y, audit_x)
    audit_scores = blend(fit_x, fit_y, audit_x, audit_reference)
    grouped_audit_scores = audit_scores
    grouped_audit_f1 = macro_f1(audit_scores, audit_ids, labels)
    cross_report = None
    cross_config = None
    explicit_config = None
    if args.feature_cross or args.context_cross:
        selection_scores = blend(fit_x, fit_y, select_x, select_reference)
        cross, cross_trials = tune_cross(fit_x, fit_y, select_x, select_ids, labels, selection_scores,
                                         args.context_cross)
        pair_trials = [row for row in cross_trials if row['interactions'] and not row['context']]
        main_trials = [row for row in cross_trials if not row['interactions'] and not row['context']]
        best_cross = max(pair_trials, key=lambda row: row['f1_at_5'])
        best_main = max(main_trials, key=lambda row: row['f1_at_5'])
        matched_main = dict(best_cross, interactions=False)
        audit_with_pairs = apply_cross(cross, audit_x, audit_scores, best_cross)
        audit_main = apply_cross(cross, audit_x, audit_scores, best_main)
        audit_matched_main = apply_cross(cross, audit_x, audit_scores, matched_main)
        best_cross_config = max(cross_trials, key=lambda row: row['f1_at_5'])
        explicit_config = max((row for row in cross_trials if row['interactions'] or row['context']),
                              key=lambda row: row['f1_at_5'])
        if best_cross_config['f1_at_5'] > selection_f1:
            cross_config = best_cross_config
            selection_f1 = cross_config['f1_at_5']
            audit_scores = apply_cross(cross, audit_x, audit_scores, cross_config)
        cross_report = {
            'fit_pairs': len(cross.left), 'minimum_pair_support': 6,
            'best_with_pairs': best_cross, 'best_main_effects': best_main,
            'audit_f1_with_pairs': macro_f1(audit_with_pairs, audit_ids, labels),
            'audit_f1_main_effects': macro_f1(audit_main, audit_ids, labels),
            'audit_f1_main_effects_matched': macro_f1(audit_matched_main, audit_ids, labels),
            'selected': cross_config, 'exported_with_cross': explicit_config, 'trials': cross_trials,
        }
        if args.context_cross:
            best_context = max((row for row in cross_trials if row['context']), key=lambda row: row['f1_at_5'])
            cross_report['best_with_context'] = best_context
            cross_report['audit_f1_with_context'] = macro_f1(
                apply_cross(cross, audit_x, grouped_audit_scores, best_context),
                audit_ids, labels,
            )
        print(f"cross: pairs={len(cross.left)}, selection={selection_f1:.6f}, settings={cross_config}", flush=True)
    audit_f1 = macro_f1(audit_scores, audit_ids, labels)
    audit_reference_f1 = macro_f1(audit_reference, audit_ids, labels)
    print(f'audit: {audit_reference_f1:.6f} -> {audit_f1:.6f}', flush=True)
    all_ids, test_ids = sorted(labels), sorted(test)
    full_x, test_x = encode(all_ids), encode(test_ids)
    full_y = targets(all_ids)

    # Reuse the original full-data model when supplied and its training settings agree.
    full_history = None
    if args.reference_model is None:
        torch.manual_seed(seed)
        final = SymptomMLP(vectors, len(herbs))
        full_history, _ = train(final, full_x, full_y, None, None, best_epoch, seed, 0.001, True)
    else:
        final = SymptomMLP(vectors, len(herbs))
        checkpoint = torch.load(args.reference_model, map_location='cpu', weights_only=True)
        if (checkpoint['epochs'], checkpoint['seed'], checkpoint['fusion']['neighbor_weight'],
                checkpoint['fusion']['external_weight']) != (best_epoch, seed, 0.70, 0):
            raise ValueError('参考模型与本次实验的训练配置不一致')
        if not torch.equal(checkpoint['state_dict']['name_vectors'], vectors):
            raise ValueError('参考模型的症状向量与输入不一致')
        final.load_state_dict(checkpoint['state_dict'])
    test_reference = 0.30 * predict(final, test_x) + 0.70 * retrieve(full_x, full_y, test_x)
    test_grouped = blend(full_x, full_y, test_x, test_reference)
    scores = test_grouped
    if explicit_config is not None:
        cross_full = CrossRidge(full_x, full_y, args.context_cross)
        cross_scores = apply_cross(cross_full, test_x, test_grouped, explicit_config)
        cross_predictions = dict(zip(test_ids, rank(cross_scores).tolist()))
        write_submission(args.output_dir / 'submission_with_cross.csv', cross_predictions)
        if cross_config is not None:
            scores = apply_cross(cross_full, test_x, test_grouped, cross_config)
    write_submission(args.output_dir / 'submission.csv', dict(zip(test_ids, rank(scores).tolist())))
    report = {
        'seed': seed, 'threads': args.threads, 'mlp_epoch': best_epoch,
        'counts': dict(fit=len(fit_ids), selection=len(select_ids), audit=len(audit_ids), test=len(test_ids)),
        'selection_f1_at_5': dict(previous=reference_f1, optimized=selection_f1),
        'audit_f1_at_5': dict(previous=audit_reference_f1, grouped=grouped_audit_f1, optimized=audit_f1),
        'chosen_retrieval': dict(zip(('similarity', 'power', 'shrinkage'), key)) if key else None,
        'chosen_weight': weight,
        'retrieval_trials': trials, 'blend_trials': blend_trials,
        'feature_cross': cross_report,
        'reused_reference_model': args.reference_model is not None,
    }
    for name, payload in [('metrics', report), ('history', dict(selection=history, full_train=full_history))]:
        (args.output_dir / f'{name}.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(args.output_dir / 'submission.csv', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='按症状集合聚合并调优近邻推荐')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-model', type=Path)
    parser.add_argument('--feature-cross', action='store_true', help='比较单症状与症状对交叉特征')
    parser.add_argument('--context-cross', action='store_true', help='同时比较症状与记录症状数的交叉')
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
