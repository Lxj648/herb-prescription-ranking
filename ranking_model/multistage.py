"""Lecture 12–14 pipeline with cross-fitted retrieval and prescription-group validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data, load_name_vectors, write_submission
from optimize import CrossRidge, grouped_candidates
from recommend import multi_hot


def group_folds(ids, labels, ratios, seed):
    groups = {}
    for uid in ids:
        groups.setdefault(tuple(sorted(labels[uid])), []).append(uid)
    order = np.random.default_rng(seed).permutation(len(groups))
    buckets = np.split(order, np.rint(np.cumsum(ratios[:-1]) * len(groups)).astype(int))
    members = list(groups.values())
    return [sorted(uid for index in bucket for uid in members[index]) for bucket in buckets]


def features_for(reference, query, inputs, targets, vectors, symptom_text, herb_text, additional_scores=()):
    # Collapse repeated symptom–prescription records in the retrieval index.
    reference_x = inputs[reference]
    reference_y = targets[reference]
    unique = torch.unique(torch.cat((reference_x, reference_y), dim=1), dim=0)
    x, y = unique.split((inputs.shape[1], targets.shape[1]), dim=1)
    q = inputs[query]
    configurations = [('jaccard', 4, 2), ('bge', 10, 8)]
    scores = dict(grouped_candidates(x, y, q, vectors, configurations))
    direct, semantic = (torch.from_numpy(scores[key]) for key in configurations)
    ridge = CrossRidge(x, y, context=True)
    linear = torch.from_numpy(ridge.score(ridge.design(q), 64, True, True))
    recall = 0.55 * direct + 0.25 * semantic + 0.20 * linear
    candidates = recall.argsort(dim=1, descending=True, stable=True)[:, :80]
    seen = torch.zeros_like(recall, dtype=torch.bool).scatter_(1, candidates, True)
    for scores, count in additional_scores:
        extra = scores.masked_fill(seen, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :count]
        if seen.gather(1, extra).any():
            raise ValueError('Not enough unseen candidates to add the requested number of items')
        seen.scatter_(1, extra, True)
        candidates = torch.cat((candidates, extra), dim=1)
    prior = y.mean(dim=0)
    semantic_match = symptom_text[query] @ herb_text.T
    fields = torch.stack([
        torch.logit(direct.clamp(1e-4, 1 - 1e-4)).gather(1, candidates) / 4,
        torch.logit(semantic.clamp(1e-4, 1 - 1e-4)).gather(1, candidates) / 4,
        torch.logit(linear.clamp(1e-4, 1 - 1e-4)).gather(1, candidates) / 4,
        prior[candidates].clamp_min(1e-4).log() / 4,
        semantic_match.gather(1, candidates),
    ], dim=-1)
    return candidates, fields, recall.gather(1, candidates)


class Ranker(nn.Module):
    def __init__(self, user_dim, item_dim, num_items, deep):
        super().__init__()
        self.deep = deep
        self.user = nn.Sequential(nn.Linear(user_dim, 32), nn.LayerNorm(32), nn.GELU())
        self.item = nn.Sequential(nn.Linear(item_dim, 24), nn.LayerNorm(24), nn.GELU())
        self.item_id = nn.Embedding(num_items, 12)
        self.statistics = nn.Sequential(nn.Linear(5, 12), nn.GELU())
        width = 32 + 24 + 12 + 12
        self.cross_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(width, 20, bias=False), nn.Linear(20, width))
            for _ in range(2)
        ]) if deep else nn.ModuleList()
        self.head = nn.Sequential(
            nn.Linear(width * (2 if deep else 1), 64 if deep else 24),
            nn.GELU(), nn.Dropout(0.15), nn.Linear(64 if deep else 24, 1),
        )

    def forward(self, users, items, candidates, fields):
        user = self.user(users)[:, None, :].expand(-1, candidates.shape[1], -1)
        item = self.item(items)[candidates]
        base = torch.cat((user, item, self.item_id(candidates), self.statistics(fields)), dim=-1)
        crossed = base
        for layer in self.cross_layers:
            crossed = crossed + base * layer(crossed)
        return self.head(torch.cat((base, crossed), dim=-1) if self.deep else base).squeeze(-1)


def fit_ranker(users, items, candidates, fields, truth, deep, epochs, seed):
    torch.manual_seed(seed)
    model = Ranker(users.shape[1], items.shape[1], len(items), deep)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    generator = torch.Generator().manual_seed(seed)
    labels = truth.gather(1, candidates)
    weights = 10 / (5 + truth.sum(dim=1))
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(users), generator=generator).split(128):
            logits = model(users[batch], items, candidates[batch], fields[batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch], reduction='none')
            loss = (loss.mean(dim=1) * weights[batch]).mean()
            if not torch.isfinite(loss):
                raise ValueError('排序模型产生非有限损失')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"{'dcn_rank' if deep else 'three_tower'} epoch={epoch + 1} loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.inference_mode()
def score(model, users, items, candidates, fields):
    return torch.cat([model(users[rows], items, candidates[rows], fields[rows]).sigmoid()
                      for rows in torch.arange(len(users)).split(256)])


def choose_columns(scores, k):
    return scores.argsort(dim=1, descending=True, stable=True)[:, :k]


def mmr(candidates, scores, item_similarity, penalty):
    row = torch.arange(len(candidates))
    available = torch.ones_like(candidates, dtype=torch.bool)
    redundancy = torch.zeros_like(scores)
    selected = []
    for _ in range(5):
        column = (scores - penalty * redundancy).masked_fill(~available, -torch.inf).argmax(dim=1)
        item = candidates[row, column]
        selected.append(item)
        available[row, column] = False
        redundancy = torch.maximum(redundancy, item_similarity[item[:, None], candidates])
    return torch.stack(selected, dim=1)


def f1(top, truth):
    return float((2 * truth.gather(1, top).sum(dim=1) / (5 + truth.sum(dim=1))).mean())


def rank_candidates(models, users, items, block):
    candidates, fields, recall = block
    coarse = score(models[0], users, items, candidates, fields)
    # Keep both recall and learned signals in coarse selection.
    pre_score = 0.5 * recall + 0.5 * coarse
    shortlist = choose_columns(pre_score, 36)
    narrowed = candidates.gather(1, shortlist)
    narrowed_fields = fields.gather(1, shortlist[:, :, None].expand(-1, -1, fields.shape[-1]))
    fine = score(models[1], users, items, narrowed, narrowed_fields)
    prior = pre_score.gather(1, shortlist)
    return narrowed, prior, fine, pre_score


def evaluate(models, users, items, block, truth, similarity, config=None):
    candidates, _, recall = block
    narrowed, prior, fine, pre_score = rank_candidates(models, users, items, block)
    baseline = candidates.gather(1, choose_columns(recall, 5))
    pre_rank = candidates.gather(1, choose_columns(pre_score, 5))
    trials = []
    if config is None:
        for blend in (0.15, 0.35, 0.60, 0.85):
            for penalty in (0.0, 0.005, 0.015, 0.035):
                top = mmr(narrowed, (1 - blend) * prior + blend * fine, similarity, penalty)
                trials.append({'fine_weight': blend, 'mmr_penalty': penalty, 'f1': f1(top, truth)})
        config = max(trials, key=lambda row: row['f1'])
    blend, penalty = config['fine_weight'], config['mmr_penalty']
    combined = (1 - blend) * prior + blend * fine
    top = mmr(narrowed, combined, similarity, penalty)
    if truth is None:
        return top, None, trials
    report = {
        'recall_top5_f1': f1(baseline, truth),
        'pre_rank_top5_f1': f1(pre_rank, truth),
        'fine_rank_without_mmr_f1': f1(mmr(narrowed, combined, similarity, 0), truth),
        'pipeline_f1': f1(top, truth),
        'recall_80_positive_coverage': float(truth.gather(1, candidates).sum() / truth.sum()),
        'pre_rank_36_positive_coverage': float(truth.gather(1, narrowed).sum() / truth.sum()),
    }
    return top, report, trials


def run(args):
    if min(args.threads, args.epochs) < 1:
        raise ValueError('epochs and threads must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    seed = 2026
    data, labels, test, herbs, symptoms = load_data(args.data_dir)
    ids = sorted(data)
    indexes = {uid: index for index, uid in enumerate(ids)}

    def index(values):
        return torch.tensor([indexes[uid] for uid in values], dtype=torch.long)

    sx = multi_hot([data[uid] for uid in ids], len(symptoms))
    y = multi_hot([labels.get(uid, ()) for uid in ids], len(herbs))
    symptom_vectors = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                        'symptom_ids', 'symptom_names')
    herb_text = F.normalize(load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                              'item_ids', 'herb_names'))
    symptom_text = F.normalize(sx @ symptom_vectors)
    users = torch.cat((sx, 4 * symptom_text, sx.sum(dim=1, keepdim=True).log1p()), dim=1)
    item_similarity = (herb_text @ herb_text.T).clamp(0, 1)
    fit, select, audit = group_folds(sorted(labels), labels, (0.8, 0.1, 0.1), seed)
    partitions = [fit, select, audit]
    group_sets = [{tuple(sorted(labels[uid])) for uid in part} for part in partitions]
    assert not any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i))

    def build(ref, query):
        return features_for(index(ref), index(query), sx, y, symptom_vectors, symptom_text, herb_text)

    def fit_models(training):
        folds = group_folds(training, labels, (1 / 3, 1 / 3, 1 / 3), seed + 1)
        blocks = []
        for i, fold in enumerate(folds):
            ref = sorted(uid for j, other in enumerate(folds) if i != j for uid in other)
            print(f'Cross-fit candidate fold {i + 1}: index={len(ref)} query={len(fold)}', flush=True)
            blocks.append(build(ref, fold))
        candidates, fields, _ = (torch.cat(tensors) for tensors in zip(*blocks))
        rows = index([uid for fold in folds for uid in fold])
        return [fit_ranker(users[rows], herb_text, candidates, fields, y[rows], deep, args.epochs, seed)
                for deep in (False, True)]

    models = fit_models(fit)
    _, selection, trials = evaluate(models, users[index(select)], herb_text, build(fit, select),
                                    y[index(select)], item_similarity)
    chosen = max(trials, key=lambda row: row['f1'])
    _, audit_report, _ = evaluate(models, users[index(audit)], herb_text, build(fit, audit),
                                  y[index(audit)], item_similarity, chosen)
    print(json.dumps({'selection': selection, 'audit': audit_report, 'chosen': chosen}), flush=True)
    training, test_ids = sorted(labels), sorted(test)
    final = fit_models(training)
    top, _, _ = evaluate(final, users[index(test_ids)], herb_text, build(training, test_ids),
                         None, item_similarity, chosen)
    write_submission(args.output_dir / 'submission.csv', dict(zip(test_ids, top.tolist())))
    torch.save({'pre_rank': final[0].state_dict(), 'rank': final[1].state_dict(), 'config': chosen},
               args.output_dir / 'rankers.pt')
    report = {'split': 'disjoint sorted herb sets', 'seed': seed, 'epochs': args.epochs,
              'counts': dict(fit=len(fit), selection=len(select), audit=len(audit), test=len(test_ids)),
              'selection': selection, 'audit': audit_report, 'chosen': chosen, 'trials': trials}
    (args.output_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='召回 → 三塔粗排 → DCN V2 精排 → MMR 重排')
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--features-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=4)
    run(parser.parse_args())
