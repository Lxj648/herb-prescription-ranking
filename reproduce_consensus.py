"""Rebuild the recorded consensus from the anchor and two frozen branch CSVs."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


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
    parser.add_argument('--anchor', type=Path, required=True)
    parser.add_argument('--branches-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    anchor = read_predictions(args.anchor.read_bytes())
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
    if raw != expected:
        raise ValueError('Consensus differs byte-for-byte from the original archive reference')
    with args.output.open('xb') as handle:
        handle.write(raw)
    print(f'{len(anchor)} users, {matches} changed sets, SHA-256 {hashlib.sha256(raw).hexdigest()}')


if __name__ == '__main__':
    main()
