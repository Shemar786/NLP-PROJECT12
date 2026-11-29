import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage2_remaining import target_task,intervention,response_signature
from stage2_fast import Journal,batched_token_scores
from stage2_capability import token_scores,profiles
from gemma_sae import Steerer
from run_gemma_pilot import JumpReLU


class RemainingTests(unittest.TestCase):
    def test_no_future_or_target_in_history(self):
        raw={'1':{'turns':[
            {'is_made_by_customer':True,'tweets':[{'text':'first customer'}]},
            {'is_made_by_customer':False,'tweets':[{'text':'previous operator'}]},
            {'is_made_by_customer':True,'tweets':[{'text':'current customer'}]},
            {'is_made_by_customer':False,'tweets':[{'text':'SECRET TARGET'}],'response_strats':['Empathy']},
            {'is_made_by_customer':True,'tweets':[{'text':'SECRET FUTURE'}]}]}}
        task=target_task('emotwics',{'id':'1:2'},raw)
        self.assertIn('previous operator',task['prompt'])
        self.assertNotIn('SECRET',task['prompt'])
        self.assertEqual(task['reference'],'SECRET TARGET')
        self.assertEqual(task['reference_strategies'],['Empathy'])

    def test_oracle_steers_and_predicted_never_routes_on_gold(self):
        sets={'category':{'a':[1,2],'b':[2,3]},'intensity':[2,4],'intensity_sign':[1,-1]}
        gold={'emotion':['a','b'],'intensity':5}
        prediction={'category':['a'],'arousal':1.}
        self.assertEqual(intervention(sets,gold,prediction,'category_oracle',1.),([1,2,3],[1.,1.,1.]))
        self.assertEqual(intervention(sets,gold,prediction,'intensity',1.),([2,4],[-1.,1.]))
        self.assertEqual(intervention(sets,gold,prediction,'intensity_oracle',1.),([2,4],[1.,-1.]))
        altered={'emotion':['b'],'intensity':3}
        self.assertEqual(intervention(sets,gold,prediction,'joint',1.),intervention(sets,altered,prediction,'joint',1.))
        self.assertEqual(response_signature('p',[1],[0.]),response_signature('p',[],[]))

    def test_append_only_recovery_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'records.jsonl';j=Journal(path);j.add({'key':'x','value':3})
            original=path.read_bytes()
            with path.open('ab') as f:f.write(b'{"key":')
            loaded=Journal(path)
            self.assertEqual(loaded.records['x']['value'],3)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(len(list(Path(tmp).glob('*.bak'))),1)
            with self.assertRaises(ValueError):loaded.add({'key':'x','value':4})

    def test_oracle_profiles_excluded(self):
        rows=[{'condition':'category_oracle','features':[1],'coefficients':[1.],'id':'a','alpha':1.}]
        self.assertEqual(len(profiles(rows,1,42)),1)

    def test_tiny_gemma_masked_batch_matches_cached_sequence(self):
        from transformers import Gemma2Config,Gemma2ForCausalLM
        torch.manual_seed(4);torch.set_num_threads(1)
        config=Gemma2Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
            sliding_window=32,attn_implementation='eager')
        model=Gemma2ForCausalLM(config).eval()
        sae=JumpReLU({'W_enc':np.random.default_rng(3).normal(size=(32,8))*.1,
            'W_dec':np.random.default_rng(4).normal(size=(8,32))*.1,
            'b_enc':np.ones(8)*.1,'b_dec':np.zeros(32),'threshold':np.ones(8)*.05})
        steer=Steerer(sae,model.model.layers[0],np.ones(8));steer.track_stats=False
        sequences=[([1,5,6],[7,8,9]),([1],[2,3,4,5]),([1,6],[8])]
        treatments=[{'features':[1,3],'coefficients':[1.,-.5]}, {'features':[2],'coefficients':[-1.]}, {'features':[],'coefficients':[]}]
        try:
            sequential=[]
            for (prefix,target),p in zip(sequences,treatments):
                steer.set([p['features']] if p['features'] else None,[p['coefficients']] if p['features'] else None)
                sequential.append(token_scores(model,'cpu',prefix,target))
            actual=batched_token_scores(model,'cpu',sequences,steer,treatments,0)
            for a,b in zip(sequential,actual):np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5)
            self.assertIsNone(steer.position_mask)
        finally:steer.remove()


if __name__=='__main__':unittest.main()

class FreezeTests(unittest.TestCase):
    def test_random_inherits_primary_alpha_not_best_random_score(self):
        from types import SimpleNamespace
        from stage2_remaining import freeze
        from stage2_study import SCORES
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'esconv'/'validation';folder.mkdir(parents=True)
            (folder.parent/'preparation.json').write_text('{}')
            plan=[('none',0.)]+[(c,a) for c in ['random_0','category','category_oracle'] for a in [-1.,0.,1.]]
            gs=[]
            for c,a in plan:
                for i in ['a','b']:
                    score=5 if (c=='category' and a==1.) or (c in ['random_0','category_oracle'] and a==-1.) else 3
                    gs.append({'key':f'{c}|{a}|{i}','condition':c,'alpha':a,'id':i,**dict.fromkeys(SCORES,score)})
            for name in ['generations.jsonl','judgments.jsonl']:
                (folder/name).write_text(''.join(json.dumps(r)+'\n' for r in gs))
            (folder/'protocol.json').write_text(json.dumps({'ids':['a','b'],'plan':plan}))
            for name in ['judge_config.json','model.json']:(folder/name).write_text('{}')
            freeze(SimpleNamespace(root=root,dataset='esconv'))
            result=json.loads((folder.parent/'frozen.json').read_text())
            self.assertEqual(result['alpha']['random_0'],1.)
            self.assertEqual(result['alpha']['category_oracle'],-1.)
