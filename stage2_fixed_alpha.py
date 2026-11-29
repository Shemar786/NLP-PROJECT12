"""Prepare a fixed-strength EmoTwiCS test from an existing corrected run."""
import argparse
from pathlib import Path
from shutil import copyfile

from stage2_protocol import file_digest, lock_config
from stage2_remaining import read


def prepare(source, target):
    if source.resolve() == target.resolve():
        raise ValueError('Use a separate output root')
    original = read(source / 'frozen.json')
    contract = read(source / 'preparation.json')
    if original['contract'] != contract or contract['dataset'] != 'emotwics' or 2 not in contract['alphas']:
        raise ValueError('Expected a frozen corrected EmoTwiCS study with +2 in the validation grid')
    for name, sha in original['validation_files'].items():
        if file_digest(source / 'validation' / name) != sha:
            raise ValueError(f'Source validation changed: {name}')
    lock_config(target / 'fixed_alpha_source.json',
                {'source': str(source.resolve()), 'source_frozen_sha256': file_digest(source/'frozen.json'), 'alpha': 2.})
    for name in ['preparation.json', 'tasks.json', 'predictions.json', 'strict_sets.json', 'excluded_tasks.json']:
        if (source / name).exists():
            lock_config(target / name, read(source / name))
    (target / 'validation').mkdir(exist_ok=True)
    for name, sha in original['validation_files'].items():
        path = target / 'validation' / name
        if not path.exists():
            copyfile(source / 'validation' / name, path)
        if file_digest(path) != sha:
            raise ValueError(f'Target validation copy changed: {name}')
    tests = read(source/'test/protocol.json')
    tasks = read(target/'tasks.json')['test']
    if tests['ids'] != [row['id'] for row in tasks]:
        raise ValueError('Held-out sample mismatch')
    lock_config(target/'frozen.json', {**original,
        'alpha': {condition: 0. if condition == 'none' else 2. for condition in contract['conditions']},
        'selection': 'Fixed-alpha exploratory follow-up. Vanilla uses 0 and all treatments use +2.'})
    print(target/'frozen.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
