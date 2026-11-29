"""CPU checks for the document study; no model download or GPU inference."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stage2_study as study


class StudyTests(unittest.TestCase):
    def test_strict_sets_never_fill_missing_labels(self):
        thresholds = dict(min_auroc=.6, min_val_auroc=.55, min_sign_consistency=.6)
        good = dict(feature_id='3', label='anger', q='.01', auroc='.7', val_auroc='.6', cohen_d='1')
        bad = {**good, 'feature_id': '4', 'label': 'shame', 'q': '.2'}
        intensity = dict(feature_id='5', type='intensity', within_r='-.2', val_within_r='-.1',
                         within_q='.01', perm_p='.01', sign_consistency='.8')
        sets = study.strict_sets([good, bad], [intensity], thresholds, 10)
        self.assertEqual(sets['category'], {'anger': [3]})
        self.assertEqual(sets['intensity_sign'], [-1])
        self.assertEqual(study.strict_sets([bad], [], thresholds, 50)['intensity'], [])

    def test_multilabel_union_and_shared_feature_coefficients(self):
        sets = {'category': {'a': [1, 2], 'b': [2, 3]}, 'intensity': [2, 4], 'intensity_sign': [1, -1]}
        f, c = study.treatment(sets, ['a', 'b'], 'joint', 2.)
        self.assertEqual(f, [1, 2, 3, 4])
        self.assertEqual(c, [2., 4., 2., -2.])
        self.assertEqual(study.treatment(sets, ['missing'], 'category', 2.), ([], []))
        self.assertEqual(study.treatment(sets, [], 'category', 2.), ([], []))

    def test_one_task_per_conversation_and_split(self):
        rows = [{'id': str(i), 'conversation_id': str(i // 2), 'split': 'test' if i < 8 else 'train',
                 'intensity': 3} for i in range(12)]
        chosen = study.sample(rows, 'test', 3, 42)
        self.assertEqual(len(chosen), 3)
        self.assertEqual(len({r['conversation_id'] for r in chosen}), 3)
        self.assertEqual(chosen, study.sample(rows, 'test', 3, 42))
        self.assertTrue(all(r['split'] == 'test' for r in chosen))

    def test_quality_parser(self):
        self.assertTrue(study.valid_rating(dict.fromkeys(study.SCORES, 3)))
        self.assertFalse(study.valid_rating(dict.fromkeys(study.SCORES, True)))
        self.assertFalse(study.valid_rating(dict.fromkeys(study.SCORES, 6)))

    def test_oracle_information_only_in_oracle_prompt(self):
        r = {'context': 'message', 'emotion': ['anger'], 'intensity': 4, 'intensity_name': 'arousal'}
        a = study.response_prompt('emotwics', r, 'joint')
        b = study.response_prompt('emotwics', {**r, 'emotion': ['Joy'], 'intensity': 1}, 'joint')
        self.assertEqual(a, b)
        self.assertIn('anger', study.response_prompt('emotwics', r, 'oracle_category'))
        self.assertNotIn('arousal', study.response_prompt('emotwics', r, 'oracle_category'))
        self.assertIn('arousal', study.response_prompt('emotwics', r, 'oracle_joint'))

    def test_freeze_and_analyze_synthetic_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(root=Path(tmp), dataset='emotwics', split='validation', seed=42, bootstrap=100)
            split = Path(tmp) / 'emotwics' / 'validation'
            split.mkdir(parents=True)
            plan = [('none', 0.), ('category', -1.), ('category', 0.), ('category', 1.)]
            rows = []
            for condition, alpha in plan:
                for i in range(3):
                    value = 4 if alpha == 1 else 3
                    rows.append({'condition': condition, 'alpha': alpha, 'id': str(i), 'context': 'x',
                                 'emotion': ['Anger'], 'intensity': i * 2 + 1, 'intensity_name': 'arousal',
                                 'response': condition, **dict.fromkeys(study.SCORES, value)})
            protocol = {'contract': {'dataset': 'emotwics'}, 'plan': plan, 'ids': ['0', '1', '2']}
            (split / 'protocol.json').write_text(json.dumps(protocol))
            study.atomic_jsonl(split / 'generations.jsonl', rows)
            study.atomic_jsonl(split / 'judgments.jsonl', rows)
            for name in ['judge_config.json', 'model.json']:
                (split / name).write_text('{}')
            study.freeze(args)
            frozen = json.loads((split.parent / 'frozen.json').read_text())
            self.assertEqual(frozen['alpha']['category'], 1.)
            preferences = [{'id': str(i), 'condition': 'category', 'alpha': a, 'reference': 'none',
                            'parsed': True, **dict.fromkeys(study.SCORES, 'win')} for a in [-1., 0., 1.] for i in range(3)]
            study.atomic_jsonl(split / 'preferences.jsonl', preferences)
            study.analyze(args)
            analysis = json.loads((split / 'analysis.json').read_text())
            gains = [r for r in analysis['table'] if r['condition'] == 'category' and r['alpha'] == 1 and r['band'] == 'all']
            self.assertTrue(all(r['delta_vs_none'] == 1. for r in gains))
            self.assertTrue((split / 'quality_by_strength.pdf').exists())


if __name__ == '__main__':
    unittest.main()
