"""Extract the verified anchor and the exact V21 cache inputs from V16_full.zip."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from reproduce_consensus import ANCHOR_MEMBER, checked_anchor

KEYS = ('grouped', 'block', 'audit', 'forward', 'calibration', 'matched', 'reserved7', 'test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('anchor'))
    args = parser.parse_args()
    members = {'reference/submission.csv': ANCHOR_MEMBER,
               'reference/split.json': 'V16_exact/cache/result_validation_v2/split.json'}
    for key in KEYS:
        name = f'herb_discount11_{key}.npz'
        members[f'cache/{name}'] = f'V16_exact/cache/temporary/{name}'
    with ZipFile(args.archive) as archive:
        checked_anchor(archive.read(ANCHOR_MEMBER))
        names = set(archive.namelist())
        if missing := set(members.values()) - names:
            raise ValueError(f'Archive is missing {sorted(missing)}')
        for relative, member in members.items():
            target = args.output_dir / relative
            if target.exists() and target.read_bytes() != archive.read(member):
                raise FileExistsError(f'Different cache already exists: {target}')
        for relative, member in members.items():
            target = args.output_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with target.open('xb') as handle:
                    handle.write(archive.read(member))
    print(f'{len(members)} verified anchor inputs prepared under {args.output_dir}')


if __name__ == '__main__':
    main()
