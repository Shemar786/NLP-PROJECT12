"""Synthetic checks for blinding reversal, study integrity, and both profiles."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_responses import read_csv, write_csv


class ResponseEvaluationTests(unittest.TestCase):
    def invoke(self, *args, success=True):
        result = subprocess.run([sys.executable, str(ROOT / 'evaluate_responses.py'), *map(str, args)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def test_profiles_and_integrity(self):
        for dataset in ('esconv', 'emotwics'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                source, study = folder / 'input.jsonl', folder / 'study'
                records = [{'id': str(i), 'condition': c, 'context': 'Customer: Help please.',
                            'response': c} for i in range(8) for c in ('none', 'combined')]
                source.write_text(''.join(json.dumps(r) + '\n' for r in records))
                args = ('build', '--dataset', dataset, '--input', source, '--output', study,
                        '--condition', 'combined')
                self.invoke(*args)
                self.invoke(*args, success=False)  # never overwrite a study
                self.invoke('score', '--study', study, success=False)
                key = {r['pair_id']: r['condition_is'] for r in read_csv(study / 'private_key.csv')}
                self.assertEqual(set(key.values()), {'A', 'B'})
                for rater in range(1, 4):
                    rows = read_csv(study / f'sheet_rater{rater}.csv')
                    for row in rows:
                        for field in row:
                            if field.startswith('preference_'):
                                row[field] = key[row['pair_id']]
                            elif field.endswith(('_A', '_B')) and not field.startswith('reply_'):
                                row[field] = '5' if field[-1] == key[row['pair_id']] else '2'
                    write_csv(study / 'ratings' / f'r{rater}.csv', rows)
                self.invoke('score', '--study', study, '--bootstrap', 100)
                summary = json.loads((study / 'summary.json').read_text())
                for metric in summary['criteria'].values():
                    self.assertEqual(metric['paired_difference'], 3)
                    self.assertEqual(metric['bootstrap_95_ci'], [3, 3])
                    self.assertEqual(metric['rating_preferences'], {'win': 24})
                returned = study / 'ratings' / 'r1.csv'
                rows = read_csv(returned)
                rows[0]['reply_A'] = 'edited'
                write_csv(returned, rows)
                self.invoke('score', '--study', study, success=False)

    def test_duplicate_sweep_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'input.jsonl'
            record = {'id': '1', 'condition': 'none', 'seeker': 'Hello', 'response': ''}
            source.write_text((json.dumps(record) + '\n') * 2)
            self.invoke('build', '--dataset', 'esconv', '--input', source, '--output', folder / 'study',
                        '--condition', 'combined', success=False)


if __name__ == '__main__':
    unittest.main()
