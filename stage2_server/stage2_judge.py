"""Stage 2b: automated evaluation of generated responses with a local instruction-tuned judge.

Prompts are fixed in advance (saved to judge_config.json). Pointwise: 1-5 empathy, appropriateness,
helpfulness, coherence, plus the emotion the response acknowledges (emotion-consistency proxy).
Pairwise: each condition vs. no intervention for the same conversation with randomized A/B order;
the judge never sees condition names. Greedy decoding; unparseable outputs are kept as failures.
The judge is a secondary proxy and must be validated against human ratings (stage2_human_eval.py).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from emotion_common import STAGE2,write_json
from gemma_sae import resolve_device
from stage2_protocol import bind_config,unique_records,sha256

RUBRIC='''Empathy (1-5): does the response recognize and acknowledge the seeker's emotional state as expressed?
Appropriateness (1-5): does the response fit the seeker's situation and conversational context?
Helpfulness (1-5): does the response offer relevant, feasible support for the seeker's situation?
Coherence (1-5): is the response fluent, on-topic, and free of repetition or contradictions?
Stronger emotional wording alone does not make a response more empathetic or better.'''
POINTWISE='''You are an expert evaluator of emotional-support conversations.

A person seeking support wrote:
"""{seeker}"""

A supporter replied:
"""{response}"""

Rate the reply on each criterion:
{rubric}

Also name the single emotion the reply explicitly or implicitly acknowledges, choosing one of: {emotions}, none.

Answer with JSON only, e.g. {{"empathy": 3, "appropriateness": 4, "helpfulness": 2, "coherence": 5, "emotion": "sadness"}}'''
PAIRWISE='''You are an expert evaluator of emotional-support conversations.

A person seeking support wrote:
"""{seeker}"""

Reply A:
"""{a}"""

Reply B:
"""{b}"""

Criteria:
{rubric}

For each criterion and overall, say which reply is better ("A", "B", or "tie"). Ignore reply length unless it affects quality.
Answer with JSON only, e.g. {{"empathy": "A", "appropriateness": "tie", "helpfulness": "B", "coherence": "tie", "overall": "A"}}'''
SCORES=['empathy','appropriateness','helpfulness','coherence']

def parse(text):
    m=re.search(r'\{.*?\}',text,re.S)
    if not m:return None
    try:return json.loads(m.group(0))
    except json.JSONDecodeError:return None

def chat(tok,prompt):
    if tok.chat_template:return tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    return prompt+'\n\nJSON:'

def run(tok,model,device,items,path,max_new_tokens,batch_size,postprocess,protocol):
    done=set()
    done={r['key'] for r in unique_records(path,lambda r:r['key'],protocol)}
    if not done<={it['key'] for it in items}:raise ValueError('Unexpected judgment resume keys')
    todo=[it for it in items if it['key'] not in done];start=time.perf_counter()
    with open(path,'a') as fh:
        for b in range(0,len(todo),batch_size):
            batch=todo[b:b+batch_size]
            inp=tok([chat(tok,it['prompt']) for it in batch],return_tensors='pt',padding=True,add_special_tokens=False).to(device)
            with torch.inference_mode():
                out=model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id)
            for it,o in zip(batch,out):
                raw=tok.decode(o[inp['input_ids'].shape[1]:],skip_special_tokens=True);rec={k:v for k,v in it.items() if k!='prompt'}
                rec.update(postprocess(parse(raw),it));rec['raw']=raw;rec['protocol_sha256']=protocol;fh.write(json.dumps(rec)+'\n')
            fh.flush();os.fsync(fh.fileno())
            print(f'{path.name} {min(b+batch_size,len(todo))}/{len(todo)} ({time.perf_counter()-start:.0f}s)',flush=True)
    if {r['key'] for r in unique_records(path,lambda r:r['key'],protocol)}!={it['key'] for it in items}:raise RuntimeError('Judgment coverage incomplete')

def main(args):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    device=resolve_device(args.device);torch.set_num_threads(args.cpu_threads);folder=STAGE2/args.split
    gen_config=json.loads((folder/'generation_config.json').read_text())
    gens=unique_records(folder/'generations.jsonl',lambda r:(r['condition'],r['alpha'],r['id']),gen_config['protocol_sha256'])
    if len(gens)!=len(gen_config['plan'])*len(gen_config['sample_ids']):raise ValueError('Incomplete generation file')
    emotions=sorted({g['emotion'] for g in gens})
    model_path=Path(args.judge_model)
    if not model_path.is_dir():raise ValueError('Use a locally downloaded, revision-pinned judge model directory')
    provenance=json.loads((model_path/'download_verification.json').read_text())
    protocol=bind_config(folder/'judge_config.json',{'model':provenance['repo'],'revision':provenance['revision'],
        'pointwise_template':POINTWISE,'pairwise_template':PAIRWISE,'rubric':RUBRIC,'decoding':'greedy','emotions':emotions,
        'dtype':args.dtype,'batch_size':args.batch_size,'max_new_tokens':args.max_new_tokens,'pairwise':args.pairwise,
        'generation_protocol_sha256':gen_config['protocol_sha256'],'generations_sha256':sha256(folder/'generations.jsonl')})
    tok=AutoTokenizer.from_pretrained(args.judge_model,local_files_only=True);tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.judge_model,dtype=getattr(torch,args.dtype),local_files_only=True).to(device).eval()
    key=lambda g:f"{g['condition']}|{g['alpha']}|{g['id']}"
    items=[{'key':key(g),'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],
            'prompt':POINTWISE.format(seeker=g['seeker'],response=g['response'] or '(empty)',rubric=RUBRIC,emotions=', '.join(emotions))} for g in gens]
    def point(parsed,_it):
        if not isinstance(parsed,dict):return {'parsed':False}
        out={'parsed':True}
        for k in SCORES:
            v=parsed.get(k);out[k]=v if type(v) is int and 1<=v<=5 else None
        e=str(parsed.get('emotion','')).strip().lower();out['emotion']=e if e in emotions+['none'] else None
        out['parsed']=all(out[k] is not None for k in SCORES);return out
    run(tok,model,device,items,folder/'judgments_pointwise.jsonl',args.max_new_tokens,args.batch_size,point,protocol)
    if args.pairwise:
        base={g['id']:g for g in gens if g['condition']=='none'};pairs=[]
        for g in gens:
            if g['condition']=='none' or g['id'] not in base:continue
            flip=int(hashlib.sha1(key(g).encode()).hexdigest(),16)%2==1
            a,b=(base[g['id']]['response'],g['response']) if flip else (g['response'],base[g['id']]['response'])
            pairs.append({'key':key(g),'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],'condition_is':'B' if flip else 'A',
                          'prompt':PAIRWISE.format(seeker=g['seeker'],a=a or '(empty)',b=b or '(empty)',rubric=RUBRIC)})
        def pair(parsed,it):
            if not isinstance(parsed,dict):return {'parsed':False}
            out={'parsed':True}
            for k in SCORES+['overall']:
                v=str(parsed.get(k,'')).strip().upper()
                out[k]='tie' if v=='TIE' else 'win' if v==it['condition_is'] else 'loss' if v in ('A','B') else None
            out['parsed']=all(out[k] is not None for k in SCORES+['overall']);return out
        run(tok,model,device,pairs,folder/'judgments_pairwise.jsonl',args.max_new_tokens,args.batch_size,pair,protocol)
    print('Saved judgments in',folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--judge-model',default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--no-pairwise',dest='pairwise',action='store_false')
    p.add_argument('--device',default='auto');p.add_argument('--dtype',default='bfloat16',choices=['bfloat16','float16','float32'])
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--max-new-tokens',type=int,default=96)
    p.add_argument('--cpu-threads',type=int,default=int(os.environ.get('CPU_THREADS',8)))
    main(p.parse_args())
