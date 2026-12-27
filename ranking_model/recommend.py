"""Train, evaluate and generate the competition's Top-5 submission."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data, load_name_vectors, pad_symptoms, read_csv, split_train, write_submission
from metrics import f1_at_5
from model import HerbRecommender


def multi_hot(rows, size):
    matrix = torch.zeros((len(rows), size))
    for index, row in enumerate(rows):
        matrix[index, sorted(row)] = 1
    return matrix


class SymptomMLP(nn.Module):
    def __init__(self, name_vectors, num_items):
        super().__init__()
        self.register_buffer('name_vectors', name_vectors)
        self.layers = nn.Sequential(
            nn.Linear(sum(name_vectors.shape), 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_items),
        )

    def forward(self, symptoms):
        semantic = symptoms @ self.name_vectors
        semantic = F.normalize(semantic) * 8
        return self.layers(torch.cat((symptoms, semantic), dim=1))


def train(model, x, y, x_val, y_val, epochs, seed, lr, weighted):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    row_weights = 10 / (5 + y.sum(dim=1))
    if not weighted:
        row_weights = torch.ones_like(row_weights)
    history = []
    best = float('-inf')
    checkpoint = None
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for indices in torch.randperm(len(y), generator=generator).split(256):
            logits = model(x[indices])
            row_loss = F.binary_cross_entropy_with_logits(logits, y[indices], reduction='none').mean(dim=1)
            loss = (row_loss * row_weights[indices]).mean()
            if not torch.isfinite(loss):
                raise ValueError('训练损失含 NaN/Inf')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        entry = {'epoch': epoch, 'loss': loss_sum / len(y)}
        if x_val is not None:
            order = rank(predict(model, x_val))
            hits = y_val.gather(1, torch.from_numpy(order)).sum(dim=1)
            f1 = float((2 * hits / (5 + y_val.sum(dim=1))).mean())
            entry['selection_f1_at_5'] = f1
            if f1 > best:
                best = f1
                checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
                best_epoch = epoch
        history.append(entry)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(type(model).__name__, json.dumps(entry), flush=True)
    if checkpoint is not None:
        model.load_state_dict(checkpoint)
        return history, best_epoch
    return history, epochs


@torch.inference_mode()
def predict(model, symptoms):
    model.eval()
    return torch.cat([model(batch).sigmoid() for batch in symptoms.split(256)]).numpy()


@torch.inference_mode()
def retrieve(train_x, train_y, query_x):
    """Estimate herb relevance from the 128 most similar training records."""
    idf = (1 + len(train_x) / (1 + train_x.sum(dim=0))).log().sqrt()
    reference = F.normalize(train_x * idf)
    query = F.normalize(query_x * idf)
    weighted_y = train_y * (10 / (5 + train_y.sum(dim=1, keepdim=True)))
    prior = weighted_y.mean(dim=0)
    result = []
    for batch in query.split(128):
        similarity = batch @ reference.T
        mask = torch.zeros_like(similarity, dtype=torch.bool)
        neighbors = similarity.topk(min(128, len(reference)), dim=1).indices
        mask.scatter_(1, neighbors, True)
        weights = similarity.pow(8).masked_fill(~mask, 0)
        result.append(((weights @ weighted_y + 0.05 * prior)
                       / (weights.sum(dim=1, keepdim=True) + 0.05)).numpy())
    return np.concatenate(result)


def rank(scores):
    if not np.isfinite(scores).all():
        raise ValueError('预测分数含 NaN/Inf')
    return np.ascontiguousarray(np.argsort(-scores, axis=1, kind='stable')[:, :5])


def macro_f1(scores, ids, labels):
    return f1_at_5(dict(zip(ids, rank(scores).tolist())), {uid: labels[uid] for uid in ids})


def external_graph(path, symptoms, herbs):
    """Align a public symptom-herb edge snapshot by exact normalized names."""
    graph = torch.zeros((len(symptoms), len(herbs)))
    if path is None:
        return graph, None

    def normalize(name):
        return ''.join(unicodedata.normalize('NFKC', name).split())

    def lookup(names):
        result = {}
        for index, name in enumerate(names):
            key = normalize(name)
            if key in result:
                raise ValueError(f'标准化后词表重名：{name}')
            result[key] = index
        return result

    symptom_index = lookup(symptoms)
    herb_index = lookup(herbs)
    rows = read_csv(path, ['symptom_name', 'herb_name'])
    for row in rows:
        s = symptom_index.get(normalize(row['symptom_name']))
        h = herb_index.get(normalize(row['herb_name']))
        if s is not None and h is not None:
            graph[s, h] = 1
    summary = {
        'snapshot': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'input_rows': len(rows),
        'matched_unique_edges': int(graph.sum()),
        'matched_symptoms': int(graph.any(dim=1).sum()),
        'matched_herbs': int(graph.any(dim=0).sum()),
    }
    return graph, summary


def combine(mlp, neighbors, knowledge, neighbor_weight, external_weight):
    return (1 - neighbor_weight) * mlp + neighbor_weight * neighbors + external_weight * knowledge


def run(args):
    if min(args.epochs, args.threads) < 1:
        raise ValueError('轮数和线程数必须为正整数')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(f'结果目录非空：{args.output_dir}')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    symptom_vectors = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                        'symptom_ids', 'symptom_names')
    herb_vectors = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                     'item_ids', 'herb_names')
    graph, external_info = external_graph(args.external_knowledge, symptoms, herbs)
    fit_and_select, audit_ids = split_train(labels, 0.10, args.seed)
    fit_ids, select_ids = split_train(fit_and_select, 1 / 9, args.seed + 1)
    fit_y, select_y = [multi_hot([labels[uid] for uid in ids], len(herbs))
                       for ids in (fit_ids, select_ids)]

    baseline = HerbRecommender(symptom_vectors, herb_vectors)
    base_history, _ = train(baseline, pad_symptoms(features, fit_ids, 'cpu'), fit_y,
                            None, None, 50, args.seed, 0.001, False)
    base_audit = predict(baseline, pad_symptoms(features, audit_ids, 'cpu'))

    def encode(ids, feature_map=features):
        return multi_hot([feature_map[uid] for uid in ids], len(symptoms))

    fit_x, select_x, audit_x = [encode(ids) for ids in (fit_ids, select_ids, audit_ids)]
    torch.manual_seed(args.seed)
    mlp = SymptomMLP(symptom_vectors, len(herbs))
    mlp_history, best_epoch = train(mlp, fit_x, fit_y, select_x, select_y,
                                    args.epochs, args.seed, 0.001, True)
    select_mlp = predict(mlp, select_x)
    select_neighbors = retrieve(fit_x, fit_y, select_x)
    select_knowledge = ((select_x @ graph) / select_x.sum(dim=1, keepdim=True)).numpy()
    external_weights = (0, 0.01, 0.025, 0.05, 0.1) if graph.any() else (0,)
    trials = []
    for external_weight in external_weights:
        for neighbor_weight in (0, 0.15, 0.30, 0.50, 0.70, 1):
            scores = combine(select_mlp, select_neighbors, select_knowledge, neighbor_weight, external_weight)
            trials.append({'neighbor_weight': neighbor_weight, 'external_weight': external_weight,
                           'selection_f1_at_5': macro_f1(scores, select_ids, labels)})
    best = max(trials, key=lambda row: row['selection_f1_at_5'])
    best_internal = max((row for row in trials if row['external_weight'] == 0),
                        key=lambda row: row['selection_f1_at_5'])

    audit_mlp = predict(mlp, audit_x)
    audit_neighbors = retrieve(fit_x, fit_y, audit_x)
    audit_knowledge = ((audit_x @ graph) / audit_x.sum(dim=1, keepdim=True)).numpy()
    audit_scores = combine(audit_mlp, audit_neighbors, audit_knowledge,
                           best['neighbor_weight'], best['external_weight'])
    internal_audit = combine(audit_mlp, audit_neighbors, audit_knowledge,
                             best_internal['neighbor_weight'], 0)
    report = {
        'seed': args.seed,
        'counts': dict(fit=len(fit_ids), selection=len(select_ids), audit=len(audit_ids), test=len(test)),
        'audit_macro_f1_at_5': {
            'two_tower_baseline': macro_f1(base_audit, audit_ids, labels),
            'mlp': macro_f1(audit_mlp, audit_ids, labels),
            'neighbors': macro_f1(audit_neighbors, audit_ids, labels),
            'internal_fusion': macro_f1(internal_audit, audit_ids, labels),
            'selected': macro_f1(audit_scores, audit_ids, labels),
        },
        'mlp_best_epoch': best_epoch,
        'selected': best,
        'external_knowledge': external_info,
        'fusion_trials': trials,
    }
    print(json.dumps(report['audit_macro_f1_at_5']), flush=True)

    all_ids, test_ids = sorted(labels), sorted(test)
    train_x = encode(all_ids)
    train_y = multi_hot([labels[uid] for uid in all_ids], len(herbs))
    test_x = encode(test_ids, test)
    torch.manual_seed(args.seed)
    final_model = SymptomMLP(symptom_vectors, len(herbs))
    final_history, _ = train(final_model, train_x, train_y, None, None, best_epoch, args.seed, 0.001, True)
    test_scores = combine(
        predict(final_model, test_x), retrieve(train_x, train_y, test_x),
        ((test_x @ graph) / test_x.sum(dim=1, keepdim=True)).numpy(),
        best['neighbor_weight'], best['external_weight'],
    )
    write_submission(args.output_dir / 'submission.csv', dict(zip(test_ids, rank(test_scores).tolist())))
    torch.save({'state_dict': final_model.state_dict(), 'seed': args.seed, 'epochs': best_epoch,
                'fusion': best}, args.output_dir / 'model.pt')
    report['runtime'] = {'numpy': np.__version__, 'torch': torch.__version__, 'threads': args.threads}
    for filename, payload in (
        ('metrics.json', report),
        ('history.json', dict(baseline=base_history, selection=mlp_history, full_train=final_history)),
    ):
        (args.output_dir / filename).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f"已生成 {args.output_dir / 'submission.csv'}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='中药处方竞赛 Top-5 离线预测')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('result'))
    parser.add_argument('--external-knowledge', type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    run(parser.parse_args())
