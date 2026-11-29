import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_steering_plots import recognition_intervals, mean_intervals


class BootstrapPlotTests(unittest.TestCase):
    def test_recognition_and_random_mean_are_metrics_not_votes(self):
        gold = ['a','a','b','b','c','c']
        pred = {'none': ['a'] * 6, 'category_predicted': gold,
                'random_0': gold, 'random_1': ['b','b','c','c','a','a']}
        rows = pd.DataFrame([dict(condition=c, id=str(i), emotion=g, category_prediction=p)
                             for c, values in pred.items() for i, (g, p) in enumerate(zip(gold, values))])
        out = recognition_intervals(rows, samples=200, seed=3)
        self.assertEqual(set(out.condition), {'none','category_predicted','random_mean'})
        for metric, function in [('macro_f1', f1_score), ('uar', recall_score)]:
            row = out[(out.condition == 'random_mean') & (out.metric == metric)].iloc[0]
            expected = np.mean([function(gold, pred[c], average='macro', zero_division=0) for c in ['random_0','random_1']])
            self.assertAlmostEqual(row.estimate, expected)
        baseline = out[out.condition == 'none']
        self.assertTrue((baseline.delta_ci_low == 0).all())
        self.assertTrue((baseline.delta_ci_high == 0).all())
        self.assertEqual(out[out.condition == 'random_mean'].n.iloc[0], 6)

    def test_paired_mean_averages_seeds_within_item(self):
        rows = pd.DataFrame([dict(condition=c, id=str(i), empathy=v + i) for c,v in
                             [('none',1),('category_predicted',2),('random_0',2),('random_1',4)] for i in range(4)])
        out = mean_intervals(rows, ['empathy'], samples=100)
        random = out[out.condition == 'random_mean'].iloc[0]
        self.assertEqual(random.difference, 2)
        self.assertEqual(random.delta_ci_low, 2)
        self.assertEqual(random.delta_ci_high, 2)
        self.assertEqual(random.n, 4)

    def test_missing_random_seed_fails(self):
        rows = pd.DataFrame([dict(condition=c,id=str(i),empathy=3) for c in ['none','random_0','random_1'] for i in range(3)])
        rows = rows[~((rows.condition == 'random_1') & (rows.id == '1'))]
        with self.assertRaises(ValueError):
            mean_intervals(rows, ['empathy'], samples=100)


if __name__ == '__main__':
    unittest.main()
