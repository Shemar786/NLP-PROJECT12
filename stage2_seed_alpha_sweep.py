"""Seed an expanded EmoTwiCS validation sweep from the completed corrected run."""
import argparse
import math
from pathlib import Path

from stage2_fast import Journal
from stage2_protocol import digest, file_digest, lock_config
from stage2_remaining import read, rows


def seed(source, target, alphas):
    if source.resolve() == target.resolve():
        raise ValueError('Use a separate expanded sweep root')
    old = source / 'validation'
    new = target / 'validation'
    before = read(old / 'protocol.json')
    previous = before['contract']
    if previous != read(source / 'preparation.json') or previous['dataset'] != 'emotwics':
        raise ValueError('Expected the corrected EmoTwiCS validation protocol')
    if len(set(alphas)) != len(alphas) or not all(math.isfinite(a) for a in alphas):
        raise ValueError('Supply distinct finite alpha values')
    contract = {**previous, 'alphas': alphas}
    lock_config(target / 'preparation.json', contract)
    for name in ['tasks.json', 'predictions.json', 'strict_sets.json',
                 'excluded_tasks.json', 'intensity_probe_config.json']:
        if (source / name).is_file():
            lock_config(target / name, read(source / name))
    if ({k: v for k, v in previous.items() if k != 'alphas'} !=
            {k: v for k, v in contract.items() if k != 'alphas'}):
        raise ValueError('Only the alpha grid can change')
    if not set(previous['alphas']) <= set(contract['alphas']):
        raise ValueError('The expanded grid must include the original grid')
    for name in ['tasks.json', 'predictions.json', 'strict_sets.json']:
        if read(source / name) != read(target / name):
            raise ValueError(f'Incompatible reuse source: {name}')
    gen = rows(old / 'generations.jsonl')
    judge = read(old / 'judge_config.json')
    if judge['generation_sha256'] != file_digest(old / 'generations.jsonl'):
        raise ValueError('Saved judge scores refer to different generations')
    if any(g['protocol_sha256'] != digest(previous) for g in gen):
        raise ValueError('Generation provenance mismatch')
    ids = before['ids']
    plan = [(c, a) for c in contract['conditions'] for a in ([0.] if c == 'none' else contract['alphas'])]
    expected = {f'{c}|{a}|{i}' for c, a in before['plan'] for i in ids}
    if {g['key'] for g in gen} != expected or len(gen) != len(expected):
        raise ValueError('Original validation generations are incomplete')
    lock_config(new / 'protocol.json', {'contract': contract, 'ids': ids, 'plan': plan},
                [new / 'generations.jsonl'])
    lock_config(new / 'model.json', read(old / 'model.json'))
    lock_config(new / 'alpha_reuse.json', {
        'source': str(old.resolve()),
        'sha256': {name: file_digest(old / name) for name in
                   ['generations.jsonl', 'judgments.jsonl', 'preferences.jsonl']}})
    for name in ['generations.jsonl', 'judgments.jsonl', 'preferences.jsonl']:
        journal = Journal(new / name)
        imported = 0
        for record in rows(old / name):
            if name != 'generations.jsonl' and not record.get('parsed'):
                continue
            if record['key'] in journal.records:
                continue
            journal.add({**record, 'protocol_sha256': digest(contract),
                         'alpha_sweep_source': str(old / name)})
            imported += 1
        print(f'{name}: imported {imported} records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/stage2_corrected/emotwics'))
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--alphas', nargs='+', type=float, required=True)
    args = parser.parse_args()
    seed(args.source, args.target, args.alphas)
