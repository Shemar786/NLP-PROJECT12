"""Join separate behavioral recognition and response-quality tasks by conversation.

Reports intervention effects and exploratory associations; does not claim mediation.
"""
import argparse
import csv
import json
import numpy as np
from scipy.stats import spearmanr
from emotion_common import STAGE2, write_json
from stage2_protocol import read_jsonl, unique, paired_mean


def association(x,y,samples,seed):
    x=np.asarray(x);y=np.asarray(y)
    if len(x)<4 or np.std(x)==0 or np.std(y)==0:return {'n':len(x),'spearman':None,'ci95':None}
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(samples):
        ix=rng.integers(0,len(x),len(x))
        if np.std(x[ix])>0 and np.std(y[ix])>0:boot.append(float(spearmanr(x[ix],y[ix]).statistic))
    return {'n':len(x),'spearman':float(spearmanr(x,y).statistic),'ci95':np.percentile(boot,[2.5,97.5]).tolist() if boot else None}


def main(args):
    folder=STAGE2/'test';rec=unique(read_jsonl(folder/'recognition.jsonl'))
    gen=unique(read_jsonl(folder/'generations.jsonl'))
    judge=unique(read_jsonl(folder/'judgments_pointwise.jsonl'))
    rows=[];out={}
    for cond in args.conditions:
        group=[r for r in rec.values() if r['condition']==cond]
        if not group:raise ValueError('Missing recognition condition: '+cond)
        if len({r['alpha'] for r in group})!=1:raise ValueError('Test must have one frozen alpha per condition')
        baselines={k[2] for k in rec if k[:2]==('none',0.)}
        if {r['id'] for r in group}!=baselines:raise ValueError('Incomplete paired recognition')
        current=[]
        for r in group:
            key=(cond,r['alpha'],r['id']);bk=('none',0.,r['id']);b=rec[bk]
            if key not in gen or bk not in gen:raise ValueError('Missing response')
            if r['seeker']!=gen[key]['seeker'] or b['seeker']!=gen[bk]['seeker']:raise ValueError('Task inputs differ')
            if key not in judge or bk not in judge or not judge[key].get('parsed') or not judge[bk].get('parsed'):
                raise ValueError('Missing/invalid paired judge scores')
            j,jb=judge[key],judge[bk]
            row={'id':r['id'],'condition':cond,'emotion':r['emotion'],'intensity':r['intensity'],
                 'delta_correct':int(r['category_prediction']==r['emotion'])-int(b['category_prediction']==b['emotion']),
                 'delta_gold_probability':r['gold_probability']-b['gold_probability'],
                 'delta_intensity_absolute_error':abs(r['intensity_prediction']-r['intensity'])-abs(b['intensity_prediction']-b['intensity']),
                 **{'delta_'+s:j[s]-jb[s] for s in ['empathy','appropriateness','helpfulness','coherence']},
                 'delta_words':len(gen[key]['response'].split())-len(gen[bk]['response'].split())}
            current.append(row);rows.append(row)
        summary={'n':len(current),'effects':{s:paired_mean([r[s] for r in current],args.bootstrap,args.seed)
                 for s in current[0] if s.startswith('delta_')}}
        summary['recognition_empathy_association']=association([r['delta_gold_probability'] for r in current],[r['delta_empathy'] for r in current],args.bootstrap,args.seed)
        summary['by_recognition_change']={str(k):{'n':sum(r['delta_correct']==k for r in current),
            'mean_empathy_change':float(np.mean([r['delta_empathy'] for r in current if r['delta_correct']==k])) if any(r['delta_correct']==k for r in current) else None} for k in [-1,0,1]}
        out[cond]=summary
    # Compare primary to each matched random realization, then average controls per conversation.
    if 'category_predicted' in out:
        primary={r['id']:r for r in rows if r['condition']=='category_predicted'}
        controls=[r for r in rows if r['condition'].startswith('random_')]
        control_names={r['condition'] for r in controls}
        if control_names:
            diffs={s:[] for s in ['delta_correct','delta_gold_probability','delta_empathy']}
            for i,p in primary.items():
                rs=[r for r in controls if r['id']==i]
                if len(rs)!=len(control_names):raise ValueError('Incomplete random controls')
                for s in diffs:diffs[s].append(p[s]-np.mean([r[s] for r in rs]))
            out['category_vs_random_mean']={s:paired_mean(d,args.bootstrap,args.seed) for s,d in diffs.items()}
    if getattr(args,'human_folder',None):
        human_path=STAGE2/args.human_folder
        human_summary=json.loads((human_path/'summary.json').read_text())
        if not human_summary.get('complete'):raise ValueError('Complete human ratings required')
        human_rows=list(csv.DictReader((human_path/'unblinded.csv').read_text().splitlines()))
        linked=[]
        for r in rows:
            ratings=[h for h in human_rows if h['condition']==r['condition'] and h['reference']=='none' and h['id']==r['id']]
            if ratings:
                linked.append({**r,'human_delta_empathy':float(np.mean([float(h['empathy_condition'])-float(h['empathy_reference']) for h in ratings]))})
        if not linked:raise ValueError('No human comparisons against none to link')
        human_out={}
        for cond in sorted({r['condition'] for r in linked}):
            rs=[r for r in linked if r['condition']==cond]
            human_out[cond]={'n':len(rs),'human_empathy_effect':paired_mean([r['human_delta_empathy'] for r in rs],args.bootstrap,args.seed),
                'recognition_empathy_association':association([r['delta_gold_probability'] for r in rs],[r['human_delta_empathy'] for r in rs],args.bootstrap,args.seed)}
        write_json(folder/'human_link_summary.json',{'conditions':human_out,'note':'Exploratory association with human ratings; not causal mediation.'})
    write_json(folder/'link_summary.json',{'conditions':out,'note':'Recognition-empathy correlations are exploratory associations, not causal mediation. Random seeds and rater repetitions are not independent conversations.'})
    with (folder/'linked_items.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Saved',folder/'link_summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--conditions',nargs='+',default=['category_predicted','shuffled_label','random_0','random_1','random_2','random_3','random_4'])
    p.add_argument('--human-folder',help='Link completed human ratings in this Stage 2 subfolder')
    p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--seed',type=int,default=42)
    main(p.parse_args())
