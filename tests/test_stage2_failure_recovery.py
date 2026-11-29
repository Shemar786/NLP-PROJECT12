import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage2_remaining import json_schema_constraint, require_stage_inputs, metrics, aggregate, SCORES


class CharTokenizer:
    eos_token_id=1000
    def __call__(self, text, add_special_tokens=False):
        return {'input_ids':[ord(c) for c in text]}


class FailureRecoveryTests(unittest.TestCase):
    def test_json_grammar_rejects_ambiguous_pair_choice(self):
        tok=CharTokenizer();allowed=json_schema_constraint(tok,2,['pair','point'])
        good=json.dumps(dict.fromkeys(SCORES,'TIE'),separators=(',',':'))
        sequence=[11,12]
        for token in tok(good)['input_ids']:
            self.assertIn(token,allowed(0,torch.tensor(sequence)));sequence.append(token)
        self.assertEqual(allowed(0,torch.tensor(sequence)),[tok.eos_token_id])
        prefix=[11,12]+tok('{"empathy":"A')['input_ids']
        self.assertNotIn(ord('|'),allowed(0,torch.tensor(prefix)))
        self.assertNotIn(ord('4'),allowed(0,torch.tensor(tok('{"empathy":')['input_ids']).new_tensor([11,12]+tok('{"empathy":')['input_ids'])))

    def test_numeric_point_grammar(self):
        tok=CharTokenizer();allowed=json_schema_constraint(tok,0,['point'])
        value=json.dumps(dict(zip(SCORES,[1,3,4,5])),separators=(',',':'))
        sequence=[]
        for token in tok(value)['input_ids']:
            self.assertIn(token,allowed(0,torch.tensor(sequence,dtype=torch.long)));sequence.append(token)
        self.assertEqual(allowed(0,torch.tensor(sequence)),[1000])

    def test_missing_prerequisite_fails_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(root=Path(tmp),dataset='emotwics',split='test')
            for function in [metrics,aggregate]:
                with self.assertRaisesRegex(ValueError,'Resume the ordered pipeline'):
                    function(args)
            self.assertFalse((Path(tmp)/'emotwics').exists())

    def test_partial_generation_is_not_treated_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'emotwics'/'test';folder.mkdir(parents=True)
            (folder/'protocol.json').write_text(json.dumps({'plan':[['none',0]],'ids':['a','b']}))
            (folder/'generations.jsonl').write_text(json.dumps({'condition':'none','alpha':0,'id':'a'})+'\n')
            args=SimpleNamespace(root=Path(tmp),dataset='emotwics',split='test')
            with self.assertRaisesRegex(ValueError,'complete test generation'):
                require_stage_inputs(args,'metrics')


if __name__=='__main__':unittest.main()
