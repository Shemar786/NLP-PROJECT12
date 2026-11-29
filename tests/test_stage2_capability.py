"""Capability scoring bookkeeping and steering-through-cache checks, no downloads."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage2_capability import profiles, multiple_choice, windows, token_scores, summarize


class CapabilityTests(unittest.TestCase):
    def test_window_targets_counted_once(self):
        for length in [2, 5, 11, 21]:
            positions = []
            for start, end, previous in windows(length, 8, 3):
                self.assertLessEqual(end - start, 8)
                positions.extend(range(max(previous, start + 1), end))
            self.assertEqual(positions, list(range(1, length)))

    def test_profiles_exclude_oracles_and_deduplicate(self):
        def row(condition, ident, feature):
            return dict(condition=condition, id=ident, features=[feature], coefficients=[2.], alpha=2.)
        rows = [row('oracle_joint', 'a', 1), row('category', 'a', 2), row('category', 'b', 2), row('category', 'c', 3)]
        a = profiles(rows, 0, 42)
        self.assertEqual(len(a), 3)
        self.assertEqual(profiles(rows, 1, 42), profiles(rows, 1, 42))
        self.assertEqual(len(profiles(rows, 1, 42)), 2)

    def test_arc_numeric_keys_and_hellaswag(self):
        p, choices, gold = multiple_choice('arc_easy', dict(question='why?', choices={'text': ['a', 'b'], 'label': ['1', '2']}, answerKey='2'))
        self.assertEqual(gold, 1)
        p, choices, gold = multiple_choice('hellaswag', dict(ctx_a='He walks.', ctx_b='then stops', activity_label='Walking', endings=[' [title] One', 'Two'], label='0'))
        self.assertIn('Then stops', p)
        self.assertNotIn('[title]', choices[0])

    def test_incremental_continuation_cache(self):
        class FakeModel:
            def __init__(self):
                self.calls = []
            def __call__(self, input_ids, use_cache, past_key_values=None):
                self.calls.append((input_ids.tolist(), past_key_values))
                return SimpleNamespace(logits=torch.zeros((1, input_ids.shape[1], 4)), past_key_values=len(self.calls))
        model = FakeModel()
        scores = token_scores(model, 'cpu', [0, 1], [2, 3, 1])
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(sum(scores), -3 * __import__('math').log(4), places=5)
        self.assertEqual([c[0] for c in model.calls], [[[0, 1]], [[2]], [[3]]])
        self.assertEqual([c[1] for c in model.calls], [None, 1, 2])

    def test_ppl_weighted_tokens_and_paired_accuracy(self):
        plan = [{'profile': 'none', 'condition': 'none'}, {'profile': 'cat', 'condition': 'category'}]
        rows = []
        for profile in ['none', 'cat']:
            for task in ['arc_easy', 'hellaswag']:
                for i in range(2):
                    rows.append(dict(task=task, profile=profile, id=str(i), correct=int(profile == 'none'), correct_norm=1))
            for i, count in enumerate([2, 6]):
                rows.append(dict(task='wikitext2', profile=profile, id=str(i), tokens=count, nll=count * (1 if profile == 'none' else 2)))
        with tempfile.TemporaryDirectory() as tmp:
            summarize(rows, plan, Path(tmp), 100, 42)
            result = json.loads((Path(tmp) / 'summary.json').read_text())
            wiki = [r for r in result['table'] if r['task'] == 'wikitext2' and r['profile'] == 'cat'][0]
            self.assertEqual(wiki['mean_nll'], 2.)
            self.assertAlmostEqual(wiki['perplexity_ratio_vs_none'], __import__('math').e)
            arc = [r for r in result['table'] if r['task'] == 'arc_easy' and r['profile'] == 'cat'][0]
            self.assertEqual(arc['correct']['change_vs_none']['difference'], -1.)


if __name__ == '__main__':
    unittest.main()
