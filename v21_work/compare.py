"""Train the graph and topic branches on prescription-family holdout folds."""
import argparse
import json
from pathlib import Path

import graph_branch
import topic_branch


def main():
    path = Path(__file__).with_name('splits.json')
    splits = json.loads(path.read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys', nargs='+', choices=list(splits), default=list(splits))
    args = parser.parse_args()
    for key in args.keys:
        split = splits[key]
        graph_branch.run(key, 36, split['train'], split['valid'])
        topic_branch.run(key, split['train'], split['valid'])


if __name__ == '__main__':
    main()
