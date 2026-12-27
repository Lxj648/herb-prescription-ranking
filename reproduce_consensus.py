"""Rebuild and verify the recorded Top-5 submission from tracked predictions."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'replay_inputs'
ANCHOR_SHA256 = 'f9cd9bc4665c424d0a822682adab23a900139382c486ee5760ad5ab3323e4022'
FINAL_SHA256 = 'ed729d482506dcce1ee9966596eed449430d5b7c95f9e3f57a7f2c97907a6568'


def read_predictions(path):
    rows = {}
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    if reader.fieldnames != ['user_id', 'item_ids']:
        raise ValueError(f'{path}: expected user_id,item_ids columns')
    for row in reader:
        uid = int(row['user_id'])
        herbs = json.loads(row['item_ids'])
        if (uid in rows or not isinstance(herbs, list) or len(herbs) != 5
                or any(type(h) is not int or not 0 <= h < 805 for h in herbs)
                or len(set(herbs)) != 5):
            raise ValueError(f'{path}: invalid predictions for user {uid}')
        rows[uid] = herbs
    return raw, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUTS)
    parser.add_argument('--output', type=Path, default=Path('submission_reproduced.csv'))
    args = parser.parse_args()

    anchor_raw, anchor = read_predictions(args.input_dir / 'ranking_anchor.csv')
    if hashlib.sha256(anchor_raw).hexdigest() != ANCHOR_SHA256:
        raise ValueError('Ranking anchor checksum differs from the verified source')
    _, family = read_predictions(args.input_dir / 'family_branch.csv')
    _, target = read_predictions(args.input_dir / 'target_branch.csv')
    if list(anchor) != list(family) or list(anchor) != list(target):
        raise ValueError('The three inputs must have identical ordered user IDs')

    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(('user_id', 'item_ids'))
    changes = 0
    for uid, fallback in anchor.items():
        candidate = family[uid] if set(family[uid]) == set(target[uid]) else fallback
        changes += set(candidate) != set(fallback)
        writer.writerow((uid, json.dumps(candidate, separators=(',', ':'))))
    raw = output.getvalue().encode('utf-8-sig')
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FINAL_SHA256:
        raise ValueError(f'Generated submission does not match the recorded checksum: {digest}')
    args.output.write_bytes(raw)
    print(f'{len(anchor)} users; {changes} changed sets; SHA-256 {digest}; output {args.output}')


if __name__ == '__main__':
    main()
