"""Stage 2c: summarize steering results; select and freeze settings on validation.

validation: per condition and alpha, mean judge composite (empathy, appropriateness, helpfulness) with a coherence
            guard (no more than --max-coherence-drop below no intervention) and a length guard; the best alpha per
            steered condition is frozen to results/stage2/frozen_config.json before any test generation.
test:       per condition means, paired conversation-bootstrap differences vs. no intervention and vs. the mean of
            random-feature controls, Holm correction over the primary comparisons, pairwise win/tie/loss,
            emotion consistency, length/repetition checks, and intensity-by-condition interaction.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,json,re
from collections import Counter
import numpy as np
from emotion_common import STAGE2,write_json,MASK
from stage2_generate import STEERED
from stage2_protocol import file_digest, unique, paired_mean

SCORES=['empathy','appropriateness','helpfulness','coherence']
PRIMARY=['category_predicted','intensity','combined']

def read(path):return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []

def text_metrics(t):
    w=t.split();tri=[tuple(w[i:i+3]) for i in range(len(w)-2)];bi=[tuple(w[i:i+2]) for i in range(len(w)-1)]
    return {'words':len(w),'distinct2':len(set(bi))/len(bi) if bi else 0.,'repeated_trigram_rate':1-len(set(tri))/len(tri) if tri else 0.,
            'emotion_word_rate':len(MASK.findall(t))/max(len(w),1),'question':float('?' in t),'empty':float(not w)}

def items(folder):
    """One row per generation with judge scores and text metrics; random_* collapsed into 'random' by mean."""
    point={r['key']:r for r in read(folder/'judgments_pointwise.jsonl')}
    rows=[]
    for g in read(folder/'generations.jsonl'):
        k=f"{g['condition']}|{g['alpha']}|{g['id']}";j=point.get(k,{})
        row={'key':k,'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],'emotion':g['emotion'],'predicted_emotion':g['predicted_emotion'],'intensity':g['intensity'],
             'response':g['response'],'steer_delta_norm':g['steer_delta_norm'],**{s:j.get(s) for s in SCORES},'judge_emotion':j.get('emotion'),'judge_parsed':j.get('parsed',False),**text_metrics(g['response'])}
        vals=[row[s] for s in SCORES[:3]];row['composite']=float(np.mean(vals)) if all(v is not None for v in vals) else None
        row['emotion_consistent']=None if row['judge_emotion'] is None else float(row['judge_emotion']==g['emotion'])
        rows.append(row)
    rnd={}
    for r in rows:
        if r['condition'].startswith('random_'):rnd.setdefault((r['alpha'],r['id']),[]).append(r)
    for (alpha,i),group in rnd.items():
        m={k:(float(np.mean([g[k] for g in group if g[k] is not None])) if any(g[k] is not None for g in group) else None) for k in SCORES+['composite','words','distinct2','repeated_trigram_rate','emotion_word_rate','question','empty','emotion_consistent','steer_delta_norm']}
        rows.append({**group[0],**m,'key':f'random|{alpha}|{i}','condition':'random','response':None,'judge_emotion':None})
    return rows

METRICS=SCORES+['composite','emotion_consistent','words','repeated_trigram_rate','distinct2','emotion_word_rate','question']

def mean(v):
    v=[x for x in v if x is not None];return float(np.mean(v)) if v else None

def paired(a,b,metric,samples,seed):
    """Paired conversation bootstrap of mean(a-b) over ids present in both."""
    da={r['id']:r[metric] for r in a if r[metric] is not None};db={r['id']:r[metric] for r in b if r[metric] is not None}
    ids=sorted(set(da)&set(db))
    if len(ids)<2:return None
    d=np.array([da[i]-db[i] for i in ids]);rng=np.random.default_rng(seed)
    boot=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(samples)])
    null=np.array([(d*rng.choice([-1,1],len(d))).mean() for _ in range(samples)])
    p=(1+np.sum(np.abs(null)>=abs(d.mean())-1e-12))/(samples+1)
    return {'n':len(ids),'diff':float(d.mean()),'ci95':list(map(float,np.percentile(boot,[2.5,97.5]))),'p_permutation':float(p)}

def holm(ps):
    order=np.argsort(ps);adj=np.empty(len(ps));running=0
    for rank,i in enumerate(order):running=max(running,min(1,(len(ps)-rank)*ps[i]));adj[i]=running
    return adj

def intensity_groups(x):return 'low (1-3)' if x<=3 else 'high (4)' if x==4 else 'very high (5)'

def summarize(rows,args):
    by={}
    for r in rows:by.setdefault((r['condition'],r['alpha']),[]).append(r)
    table=[{'condition':c,'alpha':a,'n':len(v),**{m:mean([r[m] for r in v]) for m in METRICS},'judge_parse_rate':mean([float(r['judge_parsed']) for r in v if r['condition']!='random'])} for (c,a),v in sorted(by.items(),key=lambda x:(x[0][0],x[0][1]))]
    return by,table

def main(args):
    folder=STAGE2/args.split;rows=items(folder)
    if not rows:raise FileNotFoundError(f'No generations in {folder}')
    unique(read(folder/'generations.jsonl'))
    config=json.loads((folder/'generation_config.json').read_text())
    if config.get('contract'):
        protocol=json.loads((folder/'protocol.json').read_text())
        expected={(c,a,i) for c,a in protocol['plan'] for i in protocol['sample']['ids']}
        if set(unique(read(folder/'generations.jsonl')))!=expected:raise ValueError('Generation incomplete')
        invalid=[r['key'] for r in rows if r['condition']!='random' and not r['judge_parsed']]
        if invalid:
            raise ValueError(f'{len(invalid)} missing/invalid judge ratings (examples: {invalid[:5]}). '
                'Reparse saved judgments with stage2_judge.py --reparse-only, or rerun judging to retry failed keys. '
                'Generation and recognition do not need to be repeated.')

    by,table=summarize(rows,args);out={'split':args.split,'table':table}

    base=by.get(('none',0.0)) or next(v for (c,a),v in by.items() if c=='none')
    base_coh=mean([r['coherence'] for r in base]);base_words=mean([r['words'] for r in base])
    if args.split=='validation':
        alpha={'none':0.,'prompt_gt':0.};why={}
        recognition={}
        if args.selection_metric=='recognition':
            recognition_summary=json.loads((folder/'recognition_summary.json').read_text())
            if config.get('contract') and recognition_summary.get('generation_sha256')!=file_digest(folder/'generations.jsonl'):
                raise ValueError('Recognition summary refers to different generations')
            recognition={(r['condition'],r['alpha']):r for r in recognition_summary['table']}

        for cond in STEERED:
            if not any(t['condition']==cond for t in table):continue
            cands=[t for t in table if t['condition']==cond and t['composite'] is not None]
            ok=[t for t in cands if (t['coherence'] or 0)>=(base_coh or 0)-args.max_coherence_drop and base_words and .5<=t['words']/base_words<=2]
            if not ok:raise ValueError(f'No guarded validation candidate for {cond}; revise validation sweep')
            if args.selection_metric=='recognition':
                if any((cond,t['alpha']) not in recognition for t in ok):raise ValueError('Recognition results incomplete')
                pick=max(ok,key=lambda t:(recognition[(cond,t['alpha'])]['macro_f1'],-abs(t['alpha'])))
            else:pick=max(ok,key=lambda t:(t['composite'],-abs(t['alpha'])))
            alpha[cond]=pick['alpha'];why[cond]={'composite':pick['composite'],'guards_passed':True,
                'recognition_macro_f1':recognition.get((cond,pick['alpha']),{}).get('macro_f1')}

        # Controls inherit the setting of the deployment-like category condition they are matched to.
        if 'category_predicted' not in alpha:raise ValueError('category_predicted required to freeze matched controls')
        alpha['shuffled_label']=alpha['random']=alpha['category_predicted']
        frozen={'alpha':alpha,'selection':why,'selection_metric':args.selection_metric,'rule':f'max validation {args.selection_metric}; coherence >= none - {args.max_coherence_drop}; words within 0.5-2x none',
                'baseline':{'coherence':base_coh,'words':base_words},'n_validation_conversations':len({r['id'] for r in rows})}
        frozen['contract']=config.get('contract')
        frozen['validation_files']={name:file_digest(folder/name) for name in
            ['generation_config.json','generations.jsonl','judgments_pointwise.jsonl']+
            (['recognition.jsonl','recognition_summary.json'] if args.selection_metric=='recognition' else [])}
        path=STAGE2/'frozen_config.json'
        if path.exists() and json.loads(path.read_text())!=frozen:
            if (STAGE2/'test/generations.jsonl').exists() or not args.overwrite_frozen:
                raise ValueError('Different frozen config exists; use a new output root (or --overwrite-frozen before test)')
        write_json(path,frozen);print('Frozen:',alpha)

        out['frozen']=frozen
    else:
        comps={};pvals=[]
        conds=sorted({c for c,_ in by if c!='none'})
        for cond in conds:
            v=[r for (c,a),rs in by.items() if c==cond for r in rs]
            comps[cond]={'vs_none':{m:paired(v,base,m,args.bootstrap,args.seed) for m in METRICS}}
            if 'random' in {c for c,_ in by} and cond in STEERED:
                rnd=[r for (c,a),rs in by.items() if c=='random' for r in rs];comps[cond]['vs_random']={m:paired(v,rnd,m,args.bootstrap,args.seed) for m in METRICS}
        primary=[(c,m) for c in PRIMARY if c in comps for m in ['empathy','appropriateness','helpfulness']]
        ps=[comps[c]['vs_none'][m]['p_permutation'] if comps[c]['vs_none'][m] else 1. for c,m in primary]
        for (c,m),q in zip(primary,holm(np.array(ps)) if ps else []):
            if comps[c]['vs_none'][m]:comps[c]['vs_none'][m]['p_holm']=float(q)
        out['comparisons']=comps;out['primary_family']=[f'{c}:{m}' for c,m in primary]
        pair=read(folder/'judgments_pairwise.jsonl');wtl={}
        for r in pair:
            c='random' if r['condition'].startswith('random_') else r['condition']
            for k in SCORES+['overall']:
                if r.get(k):wtl.setdefault(c,{}).setdefault(k,Counter())[r[k]]+=1
        out['pairwise_vs_none']={c:{k:dict(v) for k,v in d.items()} for c,d in wtl.items()}
        # Does steering help more for high-intensity inputs? Effect (condition - none) by intensity stratum and slope.
        inter={};base_by={r['id']:r for r in base}
        for cond in conds:
            d=[(r['intensity'],r['composite']-base_by[r['id']]['composite']) for (c,a),rs in by.items() if c==cond for r in rs
               if r['composite'] is not None and r['id'] in base_by and base_by[r['id']]['composite'] is not None]
            if len(d)<5:continue
            x,y=np.array(d).T;groups={g:{'n':int(sum(intensity_groups(v)==g for v in x)),'mean_diff':mean([b for a,b in d if intensity_groups(a)==g])} for g in ['low (1-3)','high (4)','very high (5)']}
            rng=np.random.default_rng(args.seed);slopes=[]
            for _ in range(args.bootstrap):
                s=rng.integers(0,len(x),len(x))
                if np.std(x[s])>0:slopes.append(np.polyfit(x[s],y[s],1)[0])
            inter[cond]={'by_intensity':groups,'slope':float(np.polyfit(x,y,1)[0]) if np.std(x)>0 else None,'slope_ci95':list(map(float,np.percentile(slopes,[2.5,97.5]))) if slopes else None}
        out['intensity_interaction']=inter
        out['notes']=['category_oracle is an oracle diagnostic (gold labels select features)','judge scores are a proxy pending human validation',
                      'compare words/repeated_trigram_rate differences before attributing gains to empathy']
    write_json(folder/'analysis.json',out)
    with open(folder/'per_item.csv','w',newline='') as fh:
        keys=[k for k in rows[0] if k!='response']+['response'];w=csv.DictWriter(fh,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    with open(folder/'condition_summary.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    for t in table:print(f"{t['condition']:20s} a={t['alpha']:+.1f} n={t['n']:3d} composite={t['composite']} coherence={t['coherence']} words={t['words']}")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--max-coherence-drop',type=float,default=.5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--selection-metric',choices=['recognition','composite'],default='composite')
    p.add_argument('--overwrite-frozen',action='store_true')
    main(p.parse_args())
