"""Reconstruct fold-safe and test ranks for the original submitted model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_data, load_name_vectors
from f1_graph import GraphF1, predict, train_graph
from forward_split import forward_calibration_split, forward_split
from multistage import Ranker, features_for, fit_ranker, group_folds, mmr, rank_candidates
from recommend import multi_hot


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    ids = sorted(features)
    lookup = {u: i for i, u in enumerate(ids)}

    def idx(uids):
        return [lookup[uid] for uid in uids]

    x = multi_hot([features[u] for u in ids], len(symptoms))
    first = multi_hot([[features[u][0]] for u in ids], len(symptoms))
    y = multi_hot([labels.get(u, ()) for u in ids], len(herbs))
    sv = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    hv = F.normalize(load_name_vectors(args.features_dir / 'herb_bge.npz', herbs, 'item_ids', 'herb_names'))
    sx = F.normalize(x @ sv)
    users = torch.cat((x, 4 * sx, x.sum(dim=1, keepdim=True).log1p()), dim=1)
    snorm = F.normalize(sv)
    similarity = (hv @ hv.T).clamp(0, 1)
    multi = json.loads((args.multistage / 'metrics.json').read_text())
    graph_spec = json.loads((args.graph / 'metrics.json').read_text())
    plan = multi['chosen']
    base = json.loads(args.reference.read_text())
    kernel_weight, graph_weight = base['chosen']
    if kernel_weight:
        raise ValueError('Expected the competition main submission with zero kernel weight')
    fit, select, audit = group_folds(sorted(labels), labels, (0.8, 0.1, 0.1), 2026)
    dev = sorted(fit + select)
    block = dev[len(dev) // 2:3 * len(dev) // 5]
    excluded = {tuple(sorted(labels[uid])) for uid in block}
    block_fit = [uid for uid in dev if tuple(sorted(labels[uid])) not in excluded]

    def candidates(training, queries):
        return features_for(idx(training), idx(queries), x, y, sv, sx, hv)

    def fold_scores(training, queries, full=False):
        t, q = idx(training), idx(queries)
        if full:
            checkpoint = torch.load(args.multistage / 'rankers.pt', map_location='cpu', weights_only=True)
            stages = [Ranker(users.shape[1], hv.shape[1], len(hv), deep) for deep in (False, True)]
            for model, key in zip(stages, ('pre_rank', 'rank')):
                model.load_state_dict(checkpoint[key])
                model.eval()
            checkpoint = torch.load(args.graph / 'graph_models.pt', map_location='cpu', weights_only=True)
            graphs = []
            for state in checkpoint['state_dicts']:
                graph = GraphF1(snorm, hv, [state[key] for key in ('sym_herb','herb_sym','sym_sym','herb_herb')],
                                torch.full((len(hv),), 0.01))
                graph.load_state_dict(state)
                graphs.append(graph)
        else:
            folds = group_folds(training, labels, (1 / 3, 1 / 3, 1 / 3), 2027)
            batches = [candidates(sorted(u for j, part in enumerate(folds) if i != j for u in part), fold)
                       for i, fold in enumerate(folds)]
            train_candidates, fields, _ = [torch.cat(values) for values in zip(*batches)]
            rows = idx([u for fold in folds for u in fold])
            stages = [fit_ranker(users[rows], hv, train_candidates, fields, y[rows], deep, multi['epochs'], 2026)
                      for deep in (False, True)]
            graphs = [train_graph(x[t], first[t], y[t], snorm, hv, graph_spec['chosen']['repeat_power'],
                                  graph_spec['epochs'], 2026)]
        narrowed, coarse, fine, _ = rank_candidates(stages, users[q], hv, candidates(training, queries))
        original = (1 - plan['fine_weight']) * coarse + plan['fine_weight'] * fine
        graph = torch.from_numpy(sum(predict(model, x[q], first[q]) for model in graphs) / len(graphs))
        graph = graph.gather(1, narrowed)
        graph *= original.mean(dim=1, keepdim=True) / graph.mean(dim=1, keepdim=True).clamp_min(1e-6)
        mixed = (1 - graph_weight) * original + graph_weight * graph
        top = mmr(narrowed, mixed, similarity, plan['mmr_penalty'])
        scores = torch.full((len(q), len(herbs)), -2.0)
        scores.scatter_(1, narrowed, mixed)
        scores.scatter_(1, top, torch.arange(10.0, 5.0, -1.0).expand(len(q), -1))
        return scores.numpy()

    if args.forward or args.forward_calibration:
        train, held = (forward_calibration_split if args.forward_calibration else forward_split)(labels)
        name = 'calibration' if args.forward_calibration else 'forward'
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, **{name: fold_scores(train, held), 'ids': np.array(held)})
        return
    group = fold_scores(fit, select + audit)
    continuous = fold_scores(block_fit, block)
    final = fold_scores(sorted(labels), sorted(test), full=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, grouped=group[:len(select)], audit=group[len(select):], block=continuous, test=final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='复算主提交分折分数')
    for name in ('data-dir', 'features-dir', 'multistage', 'graph', 'reference', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--forward', action='store_true')
    mode.add_argument('--forward-calibration', action='store_true')
    run(parser.parse_args())
