"""Export the final Top-5 submission from trained V21 scores and the frozen anchor."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluate import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('submission_v21_consensus.csv'))
    args = parser.parse_args()
    anchor, predictions = predict('test')
    with args.output.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('user_id', 'item_ids'))
        for uid, items in zip(anchor['ids'], predictions['consensus']):
            writer.writerow((int(uid), json.dumps(items.tolist(), separators=(',', ':'))))
    print('SHA-256', hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
