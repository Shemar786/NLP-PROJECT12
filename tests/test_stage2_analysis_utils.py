import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,recall_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage2_analysis_utils import recognition_bootstrap,paired_scalar_effect


class AnalysisUtilsTests(unittest.TestCase):
    def test_native_multilabel_metrics_match_sklearn(self):
        labels=['a','b','c']
        gold=[['a','b'],['b'],[],['c']]
        predicted=[['a'],['b','c'],[],['c']]
        rows=[]
        for condition,values in [('none',predicted),('category',gold)]:
            for i,(g,p) in enumerate(zip(gold,values)):
                rows.append(dict(condition=condition,id=str(i),conversation_id=str(i),emotion=g,category_prediction=p,
                                 intensity=i+1,intensity_prediction=i+1))
        table=recognition_bootstrap(pd.DataFrame(rows),labels,True,100,42)
        y=np.array([[int(l in v) for l in labels] for v in gold])
        p=np.array([[int(l in v) for l in labels] for v in predicted])
        baseline=table[table.condition=='none'].set_index('metric')
        self.assertAlmostEqual(baseline.loc['macro_f1','estimate'],f1_score(y,p,average='macro',zero_division=0))
        self.assertAlmostEqual(baseline.loc['uar','estimate'],recall_score(y,p,average='macro',zero_division=0))
        self.assertEqual(baseline.loc['exact_match','estimate'],.5)
        self.assertEqual(baseline.loc['macro_f1','delta_ci_low'],0.)
        self.assertEqual(baseline.loc['intensity_ccc','estimate'],1.)

    def test_single_label_fixed_label_set(self):
        frame=pd.DataFrame([dict(condition=c,id=str(i),emotion=g,category_prediction=p) for c,values in
             [('none',['a','a','b']),('category',['a','b','b'])] for i,(g,p) in enumerate(zip(['a','b','b'],values))])
        result=recognition_bootstrap(frame,['a','b','missing'],False,100,1)
        row=result[(result.condition=='category')&(result.metric=='macro_f1')].iloc[0]
        self.assertAlmostEqual(row.estimate,2/3)
        self.assertEqual(row.n_conversations,3)

    def test_cluster_pairing_uses_conversations(self):
        a=pd.DataFrame({'id':['1','2','3'],'conversation_id':['x','x','y'],'score':[3,4,5]})
        b=a.copy();b['score']-=2
        result=paired_scalar_effect(a,b,['score'],100,4).iloc[0]
        self.assertEqual(result.estimate,2.)
        self.assertEqual(result.ci_low,2.)
        self.assertEqual(result.n_conversations,2)
        with self.assertRaises(ValueError):paired_scalar_effect(a,b.iloc[:2],['score'])

    def test_unknown_label_is_not_silently_dropped(self):
        frame=pd.DataFrame([dict(condition='none',id='1',emotion=['a'],category_prediction=['unknown'])])
        with self.assertRaisesRegex(ValueError,'Unknown emotion'):
            recognition_bootstrap(frame,['a','b'],True,100,1)


if __name__=='__main__':unittest.main()
