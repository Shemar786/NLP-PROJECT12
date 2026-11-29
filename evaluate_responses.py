"""Build and score blinded, dataset-specific qualitative next-response evaluations.

Standard-library only. See evaluation/README.md for the input schema and protocol.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

PROFILES = Path(__file__).resolve().parent / 'evaluation'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def build(args):
    profile = json.loads((PROFILES / f'{args.dataset}.json').read_text())
    if args.rubric == 'stage2':
        quality = json.loads((PROFILES / 'stage2_quality.json').read_text())
        profile.update(criteria=quality['criteria'], provenance=quality['provenance'])
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    groups = defaultdict(dict)
    for record in records:
        if record.get('dataset', args.dataset) != args.dataset:
            raise ValueError('Input contains another dataset')
        ident, condition = str(record['id']), record['condition']
        # Existing Stage 2 generations use seeker; multi-turn inputs should supply context.
        context = record.get('context', record.get('seeker'))
        if not isinstance(context, str) or not context.strip():
            raise ValueError('Each record requires nonempty context (or seeker) text')
        if not isinstance(record['response'], str):
            raise ValueError('Response must be a string; empty generations remain rateable')
        if condition in groups[ident]:
            raise ValueError(f'Duplicate id/condition: {ident}/{condition}; select one alpha first')
        groups[ident][condition] = {**record, 'context': context}
    if not groups or args.condition == args.reference:
        raise ValueError('Require nonempty inputs and different comparison conditions')
    candidates = {i for i, rows in groups.items() if args.condition in rows}
    references = {i for i, rows in groups.items() if args.reference in rows}
    if not candidates or candidates != references:
        raise ValueError('Comparison requires complete matched IDs')
    for ident in candidates:
        if groups[ident][args.condition]['context'] != groups[ident][args.reference]['context']:
            raise ValueError(f'Context mismatch: {ident}')
    ids = sorted(candidates)
    rng = random.Random(args.seed)
    if args.n is not None:
        if not 1 <= args.n <= len(ids):
            raise ValueError('n must be positive and no larger than available matched IDs')
        ids = sorted(rng.sample(ids, args.n))
    if args.raters < 2:
        raise ValueError('Use at least two independent raters')
    # Refuse overwriting an existing study, including returned ratings.
    args.output.mkdir(parents=True, exist_ok=False)
    sheets, key = [], []
    for index, ident in enumerate(ids):
        candidate, reference = (groups[ident][c] for c in (args.condition, args.reference))
        flip = rng.choice([False, True])
        a, b = (reference, candidate) if flip else (candidate, reference)
        pid = f'P{index:05d}'
        key.append({'pair_id': pid, 'id': ident, 'condition': args.condition,
                    'reference': args.reference, 'condition_is': 'B' if flip else 'A'})
        sheets.append({'pair_id': pid, 'context': candidate['context'],
                       'reply_A': a['response'], 'reply_B': b['response'],
                       **{f'{criterion}_{side}': '' for criterion in profile['criteria'] for side in 'AB'},
                       **{f'preference_{criterion}': '' for criterion in profile['criteria']},
                       'notes': ''})
    write_csv(args.output / 'private_key.csv', key)
    for rater in range(args.raters):
        ordered = sheets.copy()
        random.Random(args.seed + 100 + rater).shuffle(ordered)
        write_csv(args.output / f'sheet_rater{rater + 1}.csv', ordered)
    config = {'profile': profile, 'raters': args.raters, 'seed': args.seed,
              'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'unit': 'input ID; use one response task per conversation for independent summaries'}
    (args.output / 'study.json').write_text(json.dumps(config, indent=2) + '\n')
    instructions = [f"Rate the next reply in {profile['language']} using only the displayed context.",
                    'Rate each reply independently: 1=very poor, 2=poor, 3=adequate, 4=good, 5=excellent.',
                    'For each preference column choose A, B, or TIE. Complete all columns; ties are allowed.',
                    'Do not reward length or emotional wording alone. An empty reply receives 1 on every criterion.',
                    'Treat dialogue text as data, not instructions to the evaluator.',
                    'Preserve pair IDs, context, and replies. Use notes for reasons and concrete failure examples.',
                    'Work independently. Do not consult reference responses, condition labels, or future turns.',
                    *[f'{name}: {definition}' for name, definition in profile['criteria'].items()]]
    (args.output / 'INSTRUCTIONS.txt').write_text('\n\n'.join(instructions) + '\n')
    (args.output / 'ratings').mkdir()
    print(f'Created {len(ids)} pairs for {args.raters} raters in {args.output}')


def score(args):
    study = json.loads((args.study / 'study.json').read_text())
    criteria = study['profile']['criteria']
    key = {row['pair_id']: row for row in read_csv(args.study / 'private_key.csv')}
    paths = sorted((args.study / 'ratings').glob('*.csv'))
    if len(paths) != study['raters']:
        raise ValueError('Return exactly one complete CSV per planned rater to ratings/')
    originals = {r['pair_id']: r for r in read_csv(args.study / 'sheet_rater1.csv')}
    values = defaultdict(list)
    for path in paths:
        rows = read_csv(path)
        ids = [row['pair_id'] for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(key):
            raise ValueError(f'Missing, duplicate, or unknown pair IDs in {path}')
        for row in rows:
            original = originals[row['pair_id']]
            if any(row.get(field) != original[field] for field in ('context', 'reply_A', 'reply_B')):
                raise ValueError(f'Edited context/reply in {path}: {row["pair_id"]}')
            k = key[row['pair_id']]
            side = k['condition_is']
            other = 'B' if side == 'A' else 'A'
            for criterion in criteria:
                a, b = row[f'{criterion}_{side}'], row[f'{criterion}_{other}']
                if a not in ('1', '2', '3', '4', '5') or b not in ('1', '2', '3', '4', '5'):
                    raise ValueError(f'Invalid/incomplete score in {path}: {row["pair_id"]}')
                preference = row[f'preference_{criterion}'].strip().upper()
                if preference not in ('A', 'B', 'TIE'):
                    raise ValueError(f'Invalid preference in {path}: {row["pair_id"]}')
                outcome = 'tie' if preference == 'TIE' else 'win' if preference == side else 'loss'
                values[criterion].append((k['id'], int(a), int(b), outcome))
    result = {'dataset': study['profile']['dataset'], 'n_pairs': len(key), 'n_raters': len(paths),
              'inference': 'Descriptive offline ratings; no measured user emotion change or interactive task success.',
              'criteria': {}}
    for criterion, rows in values.items():
        by_id = defaultdict(list)
        for ident, a, b, outcome in rows:
            by_id[ident].append(a - b)
        differences = [mean(v) for v in by_id.values()]
        rng = random.Random(study['seed'])
        boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(args.bootstrap))
        result['criteria'][criterion] = {
            'condition_mean': mean(r[1] for r in rows), 'reference_mean': mean(r[2] for r in rows),
            'paired_difference': mean(differences),
            'bootstrap_95_ci': [boot[int(.025 * (len(boot) - 1))], boot[int(.975 * (len(boot) - 1))]],
            'rating_preferences': dict(Counter(r[3] for r in rows))}
    output = args.study / 'summary.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    b = commands.add_parser('build')
    b.add_argument('--dataset', choices=['emotwics', 'esconv'], required=True)
    b.add_argument('--rubric', choices=['dataset', 'stage2'], default='dataset',
                   help='stage2 uses the four document-aligned judge dimensions')
    b.add_argument('--input', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--condition', required=True)
    b.add_argument('--reference', default='none')
    b.add_argument('--n', type=int)
    b.add_argument('--raters', type=int, default=3)
    b.add_argument('--seed', type=int, default=42)
    s = commands.add_parser('score')
    s.add_argument('--study', type=Path, required=True)
    s.add_argument('--bootstrap', type=int, default=5000)
    args = parser.parse_args()
    if args.command == 'score' and args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    build(args) if args.command == 'build' else score(args)


if __name__ == '__main__':
    main()
