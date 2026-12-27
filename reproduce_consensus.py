"""Rebuild the recorded consensus from the anchor and two frozen branch CSVs."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

ANCHOR_MEMBER = 'V16_exact/branches/result_global10/pilot/submission.csv'
ANCHOR_SHA256 = 'f9cd9bc4665c424d0a822682adab23a900139382c486ee5760ad5ab3323e4022'
FINAL_SHA256 = 'ed729d482506dcce1ee9966596eed449430d5b7c95f9e3f57a7f2c97907a6568'
INPUTS = Path(__file__).resolve().parent / 'replay_inputs'


def checked_anchor(raw):
    if hashlib.sha256(raw).hexdigest() != ANCHOR_SHA256:
        raise ValueError('Expected the verified 0.1924856022 anchor, not the top-level V16 submission')
    return raw


def read_predictions(raw):
    rows = {}
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    if reader.fieldnames != ['user_id', 'item_ids']:
        raise ValueError('Expected user_id,item_ids columns')
    for row in reader:
        uid = int(row['user_id'])
        herbs = json.loads(row['item_ids'])
        if (uid in rows or not isinstance(herbs, list) or len(herbs) != 5
                or any(type(h) is not int or not 0 <= h < 805 for h in herbs)
                or len(set(herbs)) != 5):
            raise ValueError(f'Invalid predictions for user {uid}')
        rows[uid] = herbs
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    anchor_input = parser.add_mutually_exclusive_group()
    anchor_input.add_argument('--anchor', type=Path, help='Verified 0.1924856022 anchor CSV')
    anchor_input.add_argument('--anchor-zip', type=Path, help='Original V16_full.zip containing the anchor')
    parser.add_argument('--branches-zip', type=Path, default=INPUTS / 'v21_frozen_predictions.zip')
    parser.add_argument('--output', type=Path, default=Path('submission_v21_reproduced.csv'))
    args = parser.parse_args()

    if args.anchor_zip is not None:
        with ZipFile(args.anchor_zip) as archive:
            anchor_bytes = archive.read(ANCHOR_MEMBER)
    else:
        anchor_path = args.anchor or INPUTS / 'anchor_0192485.csv'
        if not anchor_path.is_file():
            parser.error('Anchor missing. Use the course replay bundle or pass --anchor/--anchor-zip.')
        anchor_bytes = anchor_path.read_bytes()
    anchor = read_predictions(checked_anchor(anchor_bytes))
    if not args.branches_zip.is_file():
        parser.error('Branch predictions missing. Use the course replay bundle or pass --branches-zip.')
    with ZipFile(args.branches_zip) as archive:
        robust = read_predictions(archive.read('v21_work/submission_v21.csv'))
        propensity = read_predictions(archive.read('v21_work/submission_v21_prop.csv'))
        expected = archive.read('v21_work/submission_v21_consensus.csv')
    if list(anchor) != list(robust) or list(anchor) != list(propensity):
        raise ValueError('The anchor and both branches must have identical ordered user IDs')

    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(('user_id', 'item_ids'))
    matches = 0
    for uid, fallback in anchor.items():
        candidate = robust[uid] if set(robust[uid]) == set(propensity[uid]) else fallback
        matches += set(candidate) != set(fallback)
        writer.writerow((uid, json.dumps(candidate, separators=(',', ':'))))
    raw = output.getvalue().encode('utf-8-sig')
    digest = hashlib.sha256(raw).hexdigest()
    if raw != expected or digest != FINAL_SHA256:
        raise ValueError('Consensus differs byte-for-byte from the original archive reference')
    with args.output.open('xb') as handle:
        handle.write(raw)
    print(f'{len(anchor)} users, {matches} changed sets, SHA-256 {digest}')


if __name__ == '__main__':
    main()
