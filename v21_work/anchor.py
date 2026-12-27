"""Load the frozen top-36 anchor and reproduce cross-split validation deduplication."""

from functools import lru_cache

import numpy as np

from common import ANCHOR_ROOT, KEYS, queries, y


def cache_path(key):
    return ANCHOR_ROOT / 'cache' / f'herb_discount11_{key}.npz'


def check_ids(key, ids):
    if not np.array_equal(ids, queries[key]):
        raise ValueError(f'{key}: anchor cache IDs do not match the configured validation order')


@lru_cache(maxsize=1)
def validation_keep_masks():
    if {'matched', 'reserved7'} - set(KEYS):
        raise FileNotFoundError(ANCHOR_ROOT / 'reference/split.json')
    seen = set()
    masks = {}
    for key in KEYS:
        if key == 'test':
            continue
        with np.load(cache_path(key), allow_pickle=False) as archive:
            ids = archive['ids']
        check_ids(key, ids)
        prescriptions = [y[int(uid)] for uid in ids]
        masks[key] = np.array([prescription not in seen for prescription in prescriptions], dtype=bool)
        seen.update(prescriptions)
    return masks


def load_anchor(key):
    with np.load(cache_path(key), allow_pickle=False) as archive:
        data = {name: archive[name] for name in ('ids', 'idx', 'base', 'pilot', 'support', 'multi', 'protected')}
    check_ids(key, data['ids'])
    data['keep'] = (
        np.ones(len(data['ids']), dtype=bool) if key == 'test' else validation_keep_masks()[key].copy()
    )
    return data
