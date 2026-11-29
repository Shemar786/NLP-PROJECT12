"""Stage 2b: automated evaluation of generated responses with a local instruction-tuned judge.

Prompts are fixed in advance (saved to judge_config.json). Pointwise: 1-5 empathy, appropriateness,
helpfulness, coherence, plus the emotion the response acknowledges (emotion-consistency proxy).
Pairwise: each condition vs. no intervention for the same conversation with randomized A/B order;
the judge never sees condition names. Greedy decoding; unparseable outputs are retained and retried on resume.
Explicit schema aliases are audited; exactly identical response strings are deterministic pairwise ties.
The judge is a secondary proxy and must be validated against human ratings (stage2_human_eval.py).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from emotion_common import STAGE2,write_json
from stage2_protocol import lock_config, file_digest, unique
from gemma_sae import resolve_device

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

# Explicit schema aliases only: never infer or invent a missing score.
FIELD_ALIASES={'appropriatenity':'appropriateness',
               'appropriatenoteness':'appropriateness',
               'appropriatenation':'appropriateness'}

def normalize_fields(parsed):
    if not isinstance(parsed,dict):return None,[],None
    parsed=dict(parsed);repairs=[]
    for alias,canonical in FIELD_ALIASES.items():
        if alias in parsed:
            if canonical in parsed and parsed[canonical]!=parsed[alias]:
                return None,repairs,f'Conflicting {alias}/{canonical} fields'
            if canonical not in parsed:
                parsed[canonical]=parsed[alias];repairs.append({'from':alias,'to':canonical})
    return parsed,repairs,None


def point_result(parsed, _it, emotions):
    parsed,repairs,error=normalize_fields(parsed)
    if parsed is None:return {'parsed':False,**({'parse_error':error} if error else {})}
    out={}
    for k in SCORES:
        value=parsed.get(k)
        try:
            number=float(value)
            out[k]=int(number) if not isinstance(value,bool) and number.is_integer() and 1<=number<=5 else None
        except (TypeError,ValueError,OverflowError):out[k]=None
    e=str(parsed.get('emotion','')).strip().lower()
    out['emotion']=e if e in emotions+['none'] else None
    out['parsed']=all(out[k] is not None for k in SCORES)
    if repairs:out['parse_repairs']=repairs
    return out


def pair_result(parsed,it):
    if it.get('identical_responses'):
        return {'parsed':True,**{k:'tie' for k in SCORES+['overall']},'evaluation_method':'identical_responses'}
    parsed,repairs,error=normalize_fields(parsed)
    if parsed is None:return {'parsed':False,**({'parse_error':error} if error else {})}
    out={}
    for k in SCORES+['overall']:
        v=str(parsed.get(k,'')).strip().upper()
        out[k]='tie' if v=='TIE' else 'win' if v==it['condition_is'] else 'loss' if v in ('A','B') else None
    out['parsed']=all(out[k] is not None for k in SCORES+['overall'])
    if repairs:out['parse_repairs']=repairs
    return out


def atomic_records(path,records):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(''.join(json.dumps(r)+'\n' for r in records))
    os.replace(temporary,path)


def read_records(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    records={r['key']:r for r in rows}
    if len(records)!=len(rows):raise ValueError(f'Duplicate judge keys in {path}')
    return records


def reparse_file(path,postprocess):
    records=read_records(path);changed=0
    for key,r in records.items():
        recovered=postprocess(parse(r.get('raw','')),r)
        if r.get('parsed') and recovered.get('evaluation_method')!='identical_responses':continue
        updated={**r,**recovered}
        if recovered.get('parsed') and updated!=r:
            records[key]=updated;changed+=1

    if changed:
        backup=path.with_name(path.name+f'.before_reparse.{time.time_ns()}.bak')
        backup.write_bytes(path.read_bytes())
        atomic_records(path,records.values())
        print(f'Reparsed/normalized {changed} ratings; original saved to {backup}')
    invalid=sum(not r.get('parsed') for r in records.values())
    print(f'{path.name}: {len(records)} saved, {invalid} invalid')
    return invalid


def chat(tok,prompt):
    if tok.chat_template:return tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    return prompt+'\n\nJSON:'

def run(tok,model,device,items,path,max_new_tokens,batch_size,postprocess):
    records=read_records(path)
    for it in items:
        if it.get('identical_responses') and it['key'] not in records:
            records[it['key']]={**{k:v for k,v in it.items() if k!='prompt'},**postprocess(None,it),'raw':''}
    if any(it.get('identical_responses') for it in items):atomic_records(path,records.values())
    done={k for k,r in records.items() if r.get('parsed')}
    todo=[it for it in items if it['key'] not in done];start=time.perf_counter()
    if not todo:
        print(f'{path.name}: all {len(items)} ratings complete; skipping');return
    if any(not r.get('parsed') for r in records.values()):
        path.with_name(path.name+f'.before_retry.{time.time_ns()}.bak').write_bytes(path.read_bytes())
    for b in range(0,len(todo),batch_size):
        batch=todo[b:b+batch_size]
        inp=tok([chat(tok,it['prompt']) for it in batch],return_tensors='pt',padding=True,add_special_tokens=False).to(device)
        with torch.inference_mode():
            out=model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id)
        for it,o in zip(batch,out):
            raw=tok.decode(o[inp['input_ids'].shape[1]:],skip_special_tokens=True);rec={k:v for k,v in it.items() if k!='prompt'}
            rec.update(postprocess(parse(raw),it));rec['raw']=raw;records[it['key']]=rec
        atomic_records(path,records.values())
        print(f'{path.name} {min(b+batch_size,len(todo))}/{len(todo)} ({time.perf_counter()-start:.0f}s)',flush=True)

def main(args):
    folder=STAGE2/args.split
    gens=[json.loads(l) for l in (folder/'generations.jsonl').read_text().splitlines()]
    unique(gens)
    emotions=sorted({g['emotion'] for g in gens})
    judge_config={'model':args.judge_model,'pointwise_template':POINTWISE,'pairwise_template':PAIRWISE,'rubric':RUBRIC,
        'decoding':'greedy','emotions':emotions,'dtype':args.dtype,'max_new_tokens':args.max_new_tokens,
        'pairwise':args.pairwise,'generation_sha256':file_digest(folder/'generations.jsonl')}
    lock_config(folder/'judge_config.json',judge_config,[folder/'judgments_pointwise.jsonl',folder/'judgments_pairwise.jsonl'])

    point=lambda parsed,it:point_result(parsed,it,emotions)
    point_path=folder/'judgments_pointwise.jsonl';pair_path=folder/'judgments_pairwise.jsonl'
    invalid=reparse_file(point_path,point)
    base_responses={g['id']:g['response'] for g in gens if g['condition']=='none'}
    responses={f"{g['condition']}|{g['alpha']}|{g['id']}":g for g in gens}
    def pair_post(parsed,it):
        g=responses[it['key']]
        return pair_result(parsed,{**it,'identical_responses':g['id'] in base_responses and g['response']==base_responses[g['id']]})
    if args.pairwise:invalid+=reparse_file(pair_path,pair_post)

    if args.reparse_only:
        if invalid:raise ValueError('Unresolved judge ratings remain; run judging to retry these keys')
        return
    from transformers import AutoTokenizer,AutoModelForCausalLM
    device=resolve_device(args.device);torch.set_num_threads(args.cpu_threads)
    tok=AutoTokenizer.from_pretrained(args.judge_model);tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.judge_model,dtype=getattr(torch,args.dtype)).to(device).eval()
    key=lambda g:f"{g['condition']}|{g['alpha']}|{g['id']}"
    items=[{'key':key(g),'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],
            'prompt':POINTWISE.format(seeker=g['seeker'],response=g['response'] or '(empty)',rubric=RUBRIC,emotions=', '.join(emotions))} for g in gens]
    run(tok,model,device,items,folder/'judgments_pointwise.jsonl',args.max_new_tokens,args.batch_size,point)
    if args.pairwise:
        base={g['id']:g for g in gens if g['condition']=='none'};pairs=[]
        for g in gens:
            if g['condition']=='none' or g['id'] not in base:continue
            flip=int(hashlib.sha1(key(g).encode()).hexdigest(),16)%2==1
            a,b=(base[g['id']]['response'],g['response']) if flip else (g['response'],base[g['id']]['response'])
            pairs.append({'key':key(g),'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],'condition_is':'B' if flip else 'A','identical_responses':g['response']==base[g['id']]['response'],
                          'prompt':PAIRWISE.format(seeker=g['seeker'],a=a or '(empty)',b=b or '(empty)',rubric=RUBRIC)})
        run(tok,model,device,pairs,folder/'judgments_pairwise.jsonl',args.max_new_tokens,args.batch_size,pair_post)
    print('Saved judgments in',folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--judge-model',default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--reparse-only',action='store_true',help='Repair explicit schema aliases in saved raw judgments without loading a model')
    p.add_argument('--no-pairwise',dest='pairwise',action='store_false')
    p.add_argument('--device',default='auto');p.add_argument('--dtype',default='bfloat16',choices=['bfloat16','float16','float32'])
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--max-new-tokens',type=int,default=96)
    p.add_argument('--cpu-threads',type=int,default=int(os.environ.get('CPU_THREADS',8)))
    main(p.parse_args())
