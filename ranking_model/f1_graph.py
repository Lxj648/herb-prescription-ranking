"""Fit contribution-to-F1 predictors with training-only graphs and stress splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data, load_name_vectors, write_submission
from multistage import group_folds
from optimize import grouped_candidates
from recommend import multi_hot, rank


def normalize_rows(graph):
    return graph / graph.sum(dim=1, keepdim=True).clamp_min(1e-8)


def graphs(x, y, weights):
    xy = x.T @ (y * weights[:, None])
    xx = x.T @ (x * weights[:, None])
    yy = y.T @ (y * weights[:, None])
    xx.fill_diagonal_(0)
    yy.fill_diagonal_(0)
    return [normalize_rows(graph.sqrt()) for graph in (xy, xy.T, xx, yy)]


class GraphF1(nn.Module):
    def __init__(self, symptom_text, item_text, relations, prior):
        super().__init__()
        hidden = 64
        for name, value in zip(('sym_herb', 'herb_sym', 'sym_sym', 'herb_herb'), relations):
            self.register_buffer(name, value)
        self.register_buffer('symptom_text', symptom_text)
        self.register_buffer('item_text', item_text)
        self.register_buffer('bias', torch.logit(prior.clamp(1e-5, 0.95)))
        self.sym_id = nn.Parameter(torch.randn(len(symptom_text), hidden) * 0.12)
        self.item_id = nn.Parameter(torch.randn(len(item_text), hidden) * 0.12)
        self.sym_content = nn.Linear(symptom_text.shape[1], hidden, bias=False)
        self.item_content = nn.Linear(item_text.shape[1], hidden, bias=False)
        self.sym_update = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.item_update = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.induction = nn.Sequential(
            nn.Linear(3 * hidden + 1, 128), nn.LayerNorm(128),
            nn.GELU(), nn.Dropout(0.20), nn.Linear(128, hidden),
        )
        self.wide = nn.Linear(len(symptom_text), len(item_text), bias=False)
        nn.init.zeros_(self.wide.weight)

    def forward(self, body, first, return_context=False):
        lengths = body.sum(dim=1, keepdim=True)
        s0 = self.sym_id + self.sym_content(self.symptom_text)
        h0 = self.item_id + self.item_content(self.item_text)
        s1 = s0 + self.sym_update(torch.cat((s0, self.sym_sym @ s0, self.sym_herb @ h0), dim=1))
        h1 = h0 + self.item_update(torch.cat((h0, self.herb_herb @ h0, self.herb_sym @ s0), dim=1))
        pool = body @ s1 / lengths
        focus = first @ s1
        signal = torch.cat((pool, focus, pool * focus, lengths.log1p()), dim=1)
        context = self.induction(signal)
        logits = self.bias + (context @ h1.T) / 8 + self.wide(body / lengths.sqrt())
        return (logits, pool, context) if return_context else logits


def repeat_weights(x, first, y, power):
    _, inverse, frequency = torch.unique(torch.cat((x, first, y), dim=1), dim=0,
                                        return_inverse=True, return_counts=True)
    weights = frequency[inverse].float().pow(-power)
    return weights / weights.mean()


def score_f1(scores, targets):
    top = torch.from_numpy(rank(scores))
    return float((2 * targets.gather(1, top).sum(dim=1) / (5 + targets.sum(dim=1))).mean())


@torch.inference_mode()
def predict(model, x, first):
    model.eval()
    return torch.cat([model(x[idx], first[idx]).sigmoid()
                      for idx in torch.arange(len(x)).split(512)]).numpy()


def train_graph(x, first, y, symptom_text, herb_text, power, epochs, seed, model_factory=GraphF1):
    torch.manual_seed(seed)
    # Identical ordered symptom/label rows share their empirical evidence.
    weights = repeat_weights(x, first, y, power)
    # F1@5 is the sum of selected label contributions. Scale targets by 3
    # to keep the largest possible positive target (6/(5+1)) at 1.
    target = y * (6 / (5 + y.sum(dim=1, keepdim=True)))
    prior = (weights @ target) / weights.sum()
    model = model_factory(symptom_text, herb_text, graphs(x, y, weights), prior)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    shuffle = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(x), generator=shuffle).split(256):
            logits = model(x[batch], first[batch])
            loss = F.binary_cross_entropy_with_logits(logits, target[batch], reduction='none').mean(dim=1)
            loss = (loss * weights[batch]).mean()
            if not torch.isfinite(loss):
                raise ValueError('训练出现非有限损失')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in (1, epochs):
            print(f'graph seed={seed} repeat_power={power} epoch={epoch} loss={loss.item():.5f}', flush=True)
    return model


def support_scores(x, y, query, vectors):
    pair_rows = torch.unique(torch.cat((x, y), dim=1), dim=0)
    unique_x, unique_y = pair_rows.split((x.shape[1], y.shape[1]), dim=1)
    keys = [('jaccard', 4, 2), ('herb_profile', 10, 8), ('bge', 10, 8)]
    scores = dict(grouped_candidates(unique_x, unique_y, query, vectors, keys))
    # grouped_candidates uses the equivalent contribution scaled by five.
    return 0.60 * (0.55 * scores[keys[0]] + 0.25 * scores[keys[1]] + 0.20 * scores[keys[2]])


def blend(graph, support, weight):
    return (1 - weight) * graph + weight * support


def run(args, model_factory=GraphF1):
    if min(args.threads, args.epochs) < 1:
        raise ValueError('threads and epochs must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    ids = sorted(features)
    index = {uid: i for i, uid in enumerate(ids)}
    x = multi_hot([features[uid] for uid in ids], len(symptoms))
    first = multi_hot([[features[uid][0]] for uid in ids], len(symptoms))
    y = multi_hot([labels.get(uid, ()) for uid in ids], len(herbs))
    vectors = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                'symptom_ids', 'symptom_names')
    herb_vectors = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
    symptom_text, herb_text = F.normalize(vectors), F.normalize(herb_vectors)
    train_ids = sorted(labels)
    group_fit, selection, audit = group_folds(train_ids, labels, (0.8, 0.1, 0.1), 2026)
    # Keep a contiguous ID window from the development data as an additional
    # model-selection stress test. The grouped audit is absent from both fits.
    development = sorted(group_fit + selection)
    low, high = len(development) // 2, 3 * len(development) // 5
    block = development[low:high]
    block_groups = {tuple(sorted(labels[uid])) for uid in block}
    block_fit = [uid for uid in development if tuple(sorted(labels[uid])) not in block_groups]

    def rows(values):
        return torch.tensor([index[uid] for uid in values])

    def fit(training, power, seed):
        r = rows(training)
        return train_graph(x[r], first[r], y[r], symptom_text, herb_text, power, args.epochs, seed,
                           model_factory=model_factory)

    trials = {}
    for scenario, training, evaluation in [('grouped', group_fit, selection), ('block', block_fit, block)]:
        t, q = rows(training), rows(evaluation)
        peer = support_scores(x[t], y[t], x[q], vectors)
        for power in (0.0, 0.75):
            model = fit(training, power, 2026)
            graph = predict(model, x[q], first[q])
            for weight in (0.0, 0.25, 0.50, 0.75):
                key = (power, weight)
                trials.setdefault(key, {})[scenario] = score_f1(blend(graph, peer, weight), y[q])
        print(scenario, {str(key): values[scenario] for key, values in trials.items()}, flush=True)
    power, weight = max(trials, key=lambda key: np.mean(list(trials[key].values())))
    print(f'selected repeat_power={power}, retrieval_weight={weight}', flush=True)

    t, q = rows(group_fit), rows(audit)
    audit_model = fit(group_fit, power, 2026)
    graph = predict(audit_model, x[q], first[q])
    peer = support_scores(x[t], y[t], x[q], vectors)
    audit_scores = {'graph': score_f1(graph, y[q]), 'retrieval': score_f1(peer, y[q]),
                    'selected': score_f1(blend(graph, peer, weight), y[q])}
    print('audit', audit_scores, flush=True)

    test_ids = sorted(test)
    t, q = rows(train_ids), rows(test_ids)
    final_models = [fit(train_ids, power, seed) for seed in (2026, 2027)]
    graph = np.mean([predict(model, x[q], first[q]) for model in final_models], axis=0)
    peer = support_scores(x[t], y[t], x[q], vectors)
    result = rank(blend(graph, peer, weight))
    write_submission(args.output_dir / 'submission.csv', dict(zip(test_ids, result.tolist())))
    torch.save({'state_dicts': [model.state_dict() for model in final_models], 'retrieval_weight': weight},
               args.output_dir / 'graph_models.pt')
    report = {
        'audit': audit_scores, 'chosen': {'repeat_power': power, 'retrieval_weight': weight},
        'counts': dict(group_fit=len(group_fit), selection=len(selection), audit=len(audit), block=len(block),
                       block_fit=len(block_fit), test=len(test_ids)),
        'trials': [dict(repeat_power=p, retrieval_weight=w, **scores) for (p, w), scores in trials.items()],
        'epochs': args.epochs, 'selection_rule': 'mean of grouped selection and contiguous-window selection',
        'architecture': model_factory.__name__,
    }
    (args.output_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='多关系图和固定 Top-5 F1 目标')
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--features-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=18)
    run(parser.parse_args())
