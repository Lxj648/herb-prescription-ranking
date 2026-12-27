"""Evaluate the fixed V21 branches and the final consensus on validation folds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from anchor import load_anchor
from common import KEYS, f, y

OUT = Path(__file__).resolve().parent
VIEWS = ('family', 'target', 'consensus')


def read_scores(path, ids, *names):
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(ids, archive['ids']):
            raise ValueError(f'User ID order differs in {path.name}')
        return [archive[name] for name in names]


def top5(scores):
    return np.argsort(-scores, axis=1, kind='stable')[:, :5].copy()


def estimate_branches(key, ids, folder):
    graph, = read_scores(folder / f'gnn_{key}.npz', ids, 'mix')
    topic, = read_scores(folder / f'topic_{key}.npz', ids, 'topicmix')
    family_robust, family_mix = read_scores(folder / f'{key}.npz', ids, 'robust', 'mix')
    bag_stable, bag_mix = read_scores(folder / f'bag_{key}.npz', ids, 'stable', 'bagmix')
    prop45, prop85 = read_scores(folder / f'prop_{key}.npz', ids, 'prop0.45', 'prop0.85')
    graph_topic = .5 * graph + .5 * topic
    robust = (family_robust + bag_stable + graph_topic) / 3
    ensemble = (graph_topic + bag_mix + family_mix) / 3
    propensity = ((prop45 + prop85) / 2 + ensemble) / 2
    return robust, propensity


def predict(key, folder=OUT):
    anchor = load_anchor(key)
    ids, indexes, prior = anchor['ids'], anchor['idx'], anchor['pilot']
    adjusted = anchor['base'].copy()
    selected = (indexes[:, :, None] == prior[:, None, :]).any(2)
    adjusted += selected * np.maximum(
        np.where(~selected, adjusted, -10).max(1, keepdims=True)
        - np.where(selected, adjusted, 10).min(1, keepdims=True) + 1e-6,
        0,
    )
    base = np.zeros((len(ids), 805), np.float32)
    np.put_along_axis(base, indexes, adjusted, axis=1)

    robust, propensity = estimate_branches(key, ids, folder)
    eligible = ~anchor['multi'] & ~anchor['protected']
    family = top5((1 - .70) * base + .70 * robust)
    target = top5((1 - .50) * base + .50 * propensity)
    family[~eligible] = prior[~eligible]
    target[~eligible] = prior[~eligible]
    same_set = (np.sort(family) == np.sort(target)).all(1)
    consensus = prior.copy()
    consensus[same_set] = family[same_set]
    return anchor, dict(family=family, target=target, consensus=consensus)


def validation_utility(ids):
    truth = np.zeros((len(ids), 805), np.float32)
    for row, uid in enumerate(ids):
        herbs = y[int(uid)]
        truth[row, list(herbs)] = 2 / (5 + len(herbs))
    return truth


def family_holdouts(folder=OUT):
    splits = json.loads((folder / 'splits.json').read_text(encoding='utf-8'))
    results = {}
    for key, split in splits.items():
        ids = split['valid']
        scores = estimate_branches(key, ids, folder)
        proxy, = read_scores(folder / f'{key}.npz', ids, 'proxy')
        truth = validation_utility(ids)
        results[key] = {
            view: float(np.take_along_axis(truth, top5(values), axis=1).sum(1).mean())
            for view, values in zip(('proxy', 'family', 'target'), (proxy, *scores))
        }
    return results


def summarize(folder=OUT):
    selected = KEYS[:2]
    groups = defaultdict(lambda: np.zeros(2))
    aggregate = {view: np.zeros(4) for view in VIEWS}
    results = {}
    for key in KEYS:
        if key == 'test':
            continue
        anchor, predictions = predict(key, folder)
        ids, keep = anchor['ids'], anchor['keep']
        jac = np.load(folder / f'jaccard_{key}.npy', allow_pickle=False)
        if jac.shape != ids.shape:
            raise ValueError(f'Similarity count differs in {key}')
        hard = keep & (jac < .60)
        truth = validation_utility(ids)
        baseline = np.take_along_axis(truth, anchor['pilot'], axis=1).sum(1)
        results[key] = {}
        for view in VIEWS:
            delta = np.take_along_axis(truth, predictions[view], axis=1).sum(1) - baseline
            changed = (np.sort(predictions[view]) != np.sort(anchor['pilot'])).any(1)
            results[key][view] = {
                'delta': float(delta[keep].mean()),
                'hard_delta': float(delta[hard].mean()) if hard.any() else None,
                'changed': int(changed.sum()),
            }
            if key not in selected:
                aggregate[view] += (keep.sum(), delta[keep].sum(), hard.sum(), delta[hard].sum())
            if key not in selected and view == 'consensus':
                for uid, value in zip(ids[keep], delta[keep]):
                    groups[f[int(uid)]] += np.array([1, value])

    grouped = np.array(list(groups.values()))
    boot = np.random.default_rng(2109).poisson(1, (4000, len(grouped))) @ grouped
    results['review'] = {}
    for view, (n, total, hard_n, hard_total) in aggregate.items():
        results['review'][view] = {
            'n': int(n),
            'delta': float(total / n),
            'hard_delta': float(hard_total / hard_n) if hard_n else None,
        }
    results['review']['consensus']['ci'] = np.quantile(boot[:, 1] / boot[:, 0], [.025, .975]).tolist()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-family-holdouts', action='store_true')
    args = parser.parse_args()
    result = summarize()
    if args.include_family_holdouts:
        result['family_holdouts'] = family_holdouts()
    text = json.dumps(result, indent=2)
    if args.output is None:
        print(text)
    else:
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
