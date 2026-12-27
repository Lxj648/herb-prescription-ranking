"""Train the graph and topic branches for the selected V21 folds."""
import argparse

import graph_branch
import topic_branch
from common import training_partitions


def main():
    splits = training_partitions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys', nargs='+', choices=list(splits), default=list(splits))
    args = parser.parse_args()
    for key in args.keys:
        split = splits[key]
        graph_branch.run(key, 36, split['train'], split['valid'])
        topic_branch.run(key, split['train'], split['valid'])


if __name__ == '__main__':
    main()
