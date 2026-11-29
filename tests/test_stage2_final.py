"""CPU integration tests for study validity and resume safety; no model downloads."""
import argparse
import csv
import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stage2_protocol as protocol
import stage2_generate as generation
import stage2_recognition as recognition
import stage2_analyze as analyze
import stage2_human_eval as human
import stage2_link_analysis as link
import stage2_judge as judge


def save_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


class FinalProtocolTests(unittest.TestCase):
    def test_judge_schema_repair_preserves_raw_and_original(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ratings.jsonl'
            raw='{"empathy":2,"appropriatenity":4,"helpfulness":2,"coherence":5,"emotion":"none"}'
            original={'key':'bad','parsed':False,'raw':raw}
            save_jsonl(path,[original]);before=path.read_bytes()
            post=lambda p,it:judge.point_result(p,it,['fear'])
            self.assertEqual(judge.reparse_file(path,post),0)
            recovered=judge.read_records(path)['bad']
            self.assertEqual(recovered['appropriateness'],4)
            self.assertEqual(recovered['raw'],raw)
            self.assertEqual(next(Path(d).glob('*.bak')).read_bytes(),before)
            self.assertEqual(judge.reparse_file(path,post),0)
            self.assertEqual(len(list(Path(d).glob('*.bak'))),1)
            conflict=judge.parse(raw);conflict['appropriateness']=1
            self.assertFalse(post(conflict,{})['parsed'])
            fraction=judge.parse(raw);fraction['empathy']=2.5
            self.assertFalse(post(fraction,{})['parsed'])

    def test_observed_typos_in_both_judge_schemas(self):
        for alias in ['appropriatenity','appropriatenoteness','appropriatenation']:
            point={'empathy':2,alias:4,'helpfulness':3,'coherence':5,'emotion':'fear'}
            result=judge.point_result(point,{},['fear'])
            self.assertTrue(result['parsed']);self.assertEqual(result['appropriateness'],4)
            pair={'empathy':'B',alias:'B','helpfulness':'B','coherence':'tie','overall':'B'}
            result=judge.pair_result(pair,{'condition_is':'B'})
            self.assertTrue(result['parsed']);self.assertEqual(result['appropriateness'],'win')
            pair['appropriateness']='A'
            self.assertFalse(judge.pair_result(pair,{'condition_is':'B'})['parsed'])
        self.assertFalse(judge.point_result({'empathy':2,'helpfulness':3,'coherence':5},{},['fear'])['parsed'])

    def test_identical_replies_are_ties_even_when_judge_prefers_a_side(self):
        outcome=judge.pair_result({'overall':'A'},{'identical_responses':True,'condition_is':'A'})
        self.assertTrue(outcome['parsed'])
        self.assertTrue(all(outcome[s]=='tie' for s in judge.SCORES+['overall']))
        self.assertEqual(outcome['evaluation_method'],'identical_responses')
        self.assertFalse(judge.pair_result({'overall':'N/A'},{'condition_is':'A'})['parsed'])

    def test_judge_retries_failed_keys_without_duplicating_valid_rows(self):
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            chat_template=None;pad_token_id=0
            def __call__(self,texts,**kw):
                self.texts=texts;return Inputs(input_ids=torch.tensor([[1,2]]*len(texts)))
            def decode(self,tokens,**kw):return '{"score":4}'
        class Model:
            def generate(self,**kw):return torch.tensor([[1,2,3]]*len(kw['input_ids']))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ratings.jsonl';valid={'key':'valid','parsed':True,'score':5,'raw':'original'}
            save_jsonl(path,[valid,{'key':'invalid','parsed':False,'raw':'bad'}])
            tok=Tokenizer();items=[{'key':k,'prompt':k} for k in ['valid','invalid','missing']]
            judge.run(tok,Model(),'cpu',items,path,96,16,lambda p,it:{'parsed':True,'score':p['score']})
            records=judge.read_records(path)
            self.assertEqual(len(records),3);self.assertEqual(records['valid'],valid)
            self.assertTrue(records['invalid']['parsed'])
            self.assertEqual(len(tok.texts),2)

    def test_resume_refuses_changed_units_and_legacy_output(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';protocol.lock_config(p,{'unit':'sd','plan':[('a',1)]})
            protocol.lock_config(p,{'unit':'sd','plan':[('a',1)]})
            with self.assertRaises(ValueError):protocol.lock_config(p,{'unit':'active_mean'})
            output=Path(d)/'old.jsonl';output.touch()
            with self.assertRaises(ValueError):protocol.lock_config(Path(d)/'new.json',{},[output])

    def test_stratified_sample_exact_size_and_cap(self):
        ds=SimpleNamespace(split=np.array(['test']*10),intensity=np.array([1,2,3,4,5]*2),
                           ids=np.array([str(i) for i in range(10)]),y=np.array(list('aaabbccdde')))
        for n in [1,3,7,10,100]:
            rows=generation.stratified_sample(ds,'test',n,42,set(ds.ids))
            self.assertEqual(len(rows),min(n,10));self.assertEqual(len(set(rows)),len(rows))

    def test_random_features_are_distinct(self):
        stats={'frequency':np.linspace(.01,.9,100)};matcher=generation.RandomMatcher(stats,np.ones(100),{1,2},np.ones(100))
        for ids,scale in matcher.sets([20,21,22,23],5,42):
            self.assertEqual(len(set(ids)),4);self.assertTrue(set(ids).isdisjoint({1,2}));self.assertAlmostEqual(scale,1.)

    def test_candidate_likelihood_uses_cache_for_all_tokens(self):
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __call__(self,text,**kw):
                return Inputs(input_ids=torch.tensor([[0,1]])) if kw.get('return_tensors') else {'input_ids':[2,3]}
        class Model:
            def __init__(self):self.calls=[]
            def __call__(self,**kw):
                self.calls.append(kw)
                return SimpleNamespace(logits=torch.zeros(1,1,4),past_key_values='intervened-cache')
        model=Model();score=recognition.candidate_score(Tokenizer(),model,'cpu','prompt','multi-token')
        self.assertAlmostEqual(score,-2*np.log(4),places=6)
        self.assertEqual(len(model.calls),2)
        self.assertEqual(model.calls[1]['past_key_values'],'intervened-cache')

    def test_cached_recognition_with_actual_tiny_gemma_and_sae_hook(self):
        from transformers import Gemma2Config, Gemma2ForCausalLM
        torch.manual_seed(42)
        config=Gemma2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=4,max_position_embeddings=256,
            sliding_window=16,attn_implementation='eager')
        model=Gemma2ForCausalLM(config).eval()
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __call__(self,text,**kw):
                return Inputs(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long)) if kw.get('return_tensors') else {'input_ids':[4,5]}
        tok=Tokenizer();plain=recognition.candidate_score(tok,model,'cpu','prompt','candidate')
        sae=SimpleNamespace(p={'W_enc':torch.randn(16,4),'b_enc':torch.zeros(4),
                               'threshold':torch.zeros(4),'W_dec':torch.randn(4,16)})
        from gemma_sae import Steerer
        steer=Steerer(sae,model.model.layers[0],np.ones(4))
        steer.set([[0]],[[0.]])
        zero=recognition.candidate_score(tok,model,'cpu','prompt','candidate')
        self.assertAlmostEqual(plain,zero,places=6)
        steer.set([[0]],[[2.]])
        changed=recognition.candidate_score(tok,model,'cpu','prompt','candidate')
        self.assertGreater(abs(changed-zero),1e-6)
        self.assertEqual(len(steer.delta_norm),2) # prefill plus cached continuation
        steer.remove()

    def test_training_demonstrations_never_include_test_rows(self):
        ds=SimpleNamespace(labels=['anger','fear'],split=np.array(['train','train','test']),
            intensity=np.array([1,5,3]),y=np.array(['anger','fear','anger']),ids=np.array(['0','1','2']),
            situations=['a','b','HELDOUT SECRET'],openings=['','',''])
        shots=recognition.demonstrations(ds,'category',42)
        self.assertEqual({s['id'] for s in shots},{'0','1'})
        self.assertNotIn('HELDOUT SECRET',recognition.prompt('input','category',ds.labels,shots))

    def test_freeze_selects_recognition_not_empathy_and_is_immutable(self):
        with tempfile.TemporaryDirectory() as d,patch.object(analyze,'STAGE2',Path(d)):
            root=Path(d);folder=root/'validation';folder.mkdir()
            gens=[];judges=[];rec=[]
            for cond,a,empathy,f1 in [('none',0.,3,.2),('category_predicted',0.,3,.2),('category_predicted',1.,5,.3),('category_predicted',2.,4,.8)]:
                rec.append({'condition':cond,'alpha':a,'macro_f1':f1})
                for i in range(3):
                    g={'id':str(i),'condition':cond,'alpha':a,'emotion':'fear','predicted_emotion':'fear','intensity':3.,'response':'A supportive reply','steer_delta_norm':a}
                    gens.append(g);judges.append({'key':f'{cond}|{a}|{i}','id':str(i),'condition':cond,'alpha':a,'empathy':empathy,'appropriateness':4,'helpfulness':4,'coherence':5,'emotion':'fear','parsed':True})
            save_jsonl(folder/'generations.jsonl',gens);save_jsonl(folder/'judgments_pointwise.jsonl',judges)
            (folder/'generation_config.json').write_text('{}')
            (folder/'recognition_summary.json').write_text(json.dumps({'table':rec}));(folder/'recognition.jsonl').write_text('fixture')
            args=argparse.Namespace(split='validation',max_coherence_drop=.5,bootstrap=20,seed=42,selection_metric='recognition',overwrite_frozen=False)
            analyze.main(args)
            frozen=json.loads((root/'frozen_config.json').read_text());self.assertEqual(frozen['alpha']['category_predicted'],2.)
            self.assertEqual(frozen['alpha']['random'],2.)
            rec[2]['macro_f1']=.9;(folder/'recognition_summary.json').write_text(json.dumps({'table':rec}))
            with self.assertRaises(ValueError):analyze.main(args)

    def test_human_arbitrary_reference_sampling_and_conversation_inference(self):
        with tempfile.TemporaryDirectory() as d,patch.object(human,'STAGE2',Path(d)):
            root=Path(d);gens=[]
            for i in range(12):
                for cond,a in [('none',0.),('category_predicted',1.),('random_0',1.),('prompt_gt',0.)]:
                    gens.append({'id':str(i),'condition':cond,'alpha':a,'emotion':['fear','anger'][i%2],
                                 'intensity':i%5+1,'seeker':f'message {i}','response':cond+' response'})
            save_jsonl(root/'test/generations.jsonl',gens)
            (root/'frozen_config.json').write_text(json.dumps({'alpha':{'none':0.,'category_predicted':1.,'random':1.,'prompt_gt':0.}}))
            args=argparse.Namespace(split='test',n=10,raters=3,seed=42,folder='human_eval',
                conditions=[],comparisons=['category_predicted:none','category_predicted:random_0','category_predicted:prompt_gt'])
            human.build(args);folder=root/'human_eval'
            keys={r['pair_id']:r for r in csv.DictReader(io.StringIO((folder/'key.csv').read_text()))}
            sheets=[]
            for k in range(1,4):
                sheet=list(csv.DictReader(io.StringIO((folder/f'sheet_rater{k}.csv').read_text())));sheets.append([r['pair_id'] for r in sheet])
                self.assertEqual(len(sheet),30)
                for r in sheet:
                    side=keys[r['pair_id']]['condition_is']
                    for score in human.SCORES:
                        for x in 'AB':r[f'{score}_{x}']='5' if x==side else '3'
                    r['preference']=side
                human.csv_write(folder/f'ratings/rater{k}.csv',sheet)
            self.assertNotEqual(sheets[0],sheets[1]);self.assertNotIn('condition',sheet[0])
            score_args=argparse.Namespace(folder='human_eval',allow_partial=False,bootstrap=100,seed=42,minimum_effect=.3,power=.8,alpha=.05)
            human.score(score_args);summary=json.loads((folder/'summary.json').read_text())
            for value in summary['comparisons'].values():
                self.assertEqual(value['empathy']['n'],10) # not 30 independent raters
                self.assertAlmostEqual(value['empathy']['difference'],2.)
                self.assertEqual(value['empathy']['ci95'],[2.,2.])
            self.assertEqual(summary['agreement']['empathy']['krippendorff_alpha_ordinal'],1.)
            # Rebuild preserves already prepared sheets.
            before=(folder/'sheet_rater1.csv').read_text();human.build(args)
            self.assertEqual(before,(folder/'sheet_rater1.csv').read_text())
            (folder/'ratings/rater3.csv').write_text((folder/'ratings/rater3.csv').read_text().splitlines()[0]+'\n')
            with self.assertRaises(ValueError):human.score(score_args)

    def test_link_checks_pairing_and_retains_recognition_empathy_failures(self):
        with tempfile.TemporaryDirectory() as d,patch.object(link,'STAGE2',Path(d)):
            folder=Path(d)/'test';rec=[];gen=[];judge=[]
            for i in range(5):
                for cond,a in [('none',0.),('category_predicted',1.),('random_0',1.)]:
                    active=cond=='category_predicted'
                    rec.append({'id':str(i),'condition':cond,'alpha':a,'emotion':'fear','intensity':3,'seeker':str(i),
                                'category_prediction':'fear' if active else 'anger','intensity_prediction':3,
                                'gold_probability':.9 if active else .1})
                    gen.append({'id':str(i),'condition':cond,'alpha':a,'seeker':str(i),'response':'some response'})
                    judge.append({'id':str(i),'condition':cond,'alpha':a,'parsed':True,**{s:2 if active else 3 for s in human.SCORES}})
            save_jsonl(folder/'recognition.jsonl',rec);save_jsonl(folder/'generations.jsonl',gen);save_jsonl(folder/'judgments_pointwise.jsonl',judge)
            args=argparse.Namespace(conditions=['category_predicted','random_0'],bootstrap=100,seed=42)
            link.main(args);out=json.loads((folder/'link_summary.json').read_text())['conditions']
            self.assertEqual(out['category_predicted']['effects']['delta_correct']['difference'],1.)
            self.assertEqual(out['category_predicted']['effects']['delta_empathy']['difference'],-1.)
            self.assertEqual(out['category_vs_random_mean']['delta_correct']['n'],5)
            save_jsonl(folder/'judgments_pointwise.jsonl',judge[:-1])
            with self.assertRaises(ValueError):link.main(args)


if __name__=='__main__':unittest.main()
