"""Meaningful checks for resume safety and steering-control invariants."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from stage2_protocol import bind_config, records, unique_records, coalesce
from stage2_generate import stratified_sample, RandomMatcher
from stage2_analyze import paired


class ProtocolTests(unittest.TestCase):
    def test_changed_config_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json'
            a=bind_config(p,{'unit':'sd','alpha':[0,1]})
            self.assertEqual(a,bind_config(p,{'unit':'sd','alpha':[0,1]}))
            with self.assertRaises(ValueError):bind_config(p,{'unit':'active_mean','alpha':[0,1]})

    def test_torn_final_record_recovers_without_losing_complete_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.jsonl';p.write_bytes(b'{"id":1}\n{"id":')
            self.assertEqual(records(p),[{'id':1}])
            self.assertEqual(p.read_bytes(),b'{"id":1}\n')
            self.assertEqual(len(list(Path(d).glob('*.torn.*'))),1)
            p.write_bytes(b'bad\n{"id":2}\n')
            with self.assertRaises(ValueError):records(p)

    def test_duplicate_and_wrong_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.jsonl'
            p.write_text('{"id":1,"protocol_sha256":"a"}\n')
            with self.assertRaises(ValueError):unique_records(p,lambda r:r['id'],'b')
            p.write_text(p.read_text()*2)
            with self.assertRaises(ValueError):unique_records(p,lambda r:r['id'],'a')

    def test_sampling_exact_size_and_emotion_coverage(self):
        ds=SimpleNamespace(split=np.array(['validation']*40),intensity=np.array([1,2,3,4]*10),
            ids=np.array([str(i) for i in range(40)]),y=np.array(['a']*30+['b']*8+['c']*2))
        for n in (3,7,20,40):
            rows=stratified_sample(ds,'validation',n,42,set(ds.ids))
            self.assertEqual(len(rows),n)
            self.assertEqual(len(set(rows)),n)
            self.assertEqual(set(ds.y[rows]),{'a','b','c'})
        with self.assertRaises(ValueError):stratified_sample(ds,'validation',41,42,set(ds.ids))

    def test_combined_coefficients_apply_a_feature_once(self):
        self.assertEqual(coalesce([2,4,2],[1,-1,3]),([2,4],[4.,-1.]))

    def test_random_controls_are_unique_and_exclude_real_features(self):
        stats={'frequency':np.linspace(.01,.8,100)}
        matcher=RandomMatcher(stats,np.ones(100),{0,1,2},np.ones(100))
        for ids,scale in matcher.sets([0,1,2],5,42):
            self.assertEqual(len(set(ids)),3)
            self.assertFalse(set(ids)&{0,1,2})
            self.assertTrue(np.isfinite(scale))

    def test_identical_paired_scores_have_zero_effect_and_unit_p(self):
        a=[{'id':str(i),'empathy':3} for i in range(8)]
        result=paired(a,a,'empathy',100,42)
        self.assertEqual(result['diff'],0)
        self.assertEqual(result['ci95'],[0,0])
        self.assertEqual(result['p_permutation'],1)


if __name__=='__main__':unittest.main()
