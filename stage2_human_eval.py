"""Build bounded, blinded paired studies; score conversation-level human effects.

The private key and study config must NOT be distributed to raters.
Three comparisons x 100 conversations x three raters = 900 pair ratings.
"""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from statistics import NormalDist
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from emotion_common import STAGE2, write_json
from stage2_protocol import read_jsonl, unique, lock_config, file_digest, paired_mean

SCORES=['empathy','appropriateness','helpfulness','coherence']
INSTRUCTIONS='''Each row contains a message and two possible supportive replies. Rate BOTH replies independently.
Empathy: accurately recognizes and acknowledges the person's feelings without exaggerating them.
Appropriateness: fits the situation and conversational context.
Helpfulness: provides relevant and feasible support (including useful listening or questions).
Coherence: fluent, on topic, and free of repetition or contradiction.
Use: 1=very poor, 2=poor, 3=adequate, 4=good, 5=excellent.
Then choose the better reply overall: A, B, or TIE. Ties are allowed.
Stronger emotional wording or greater length alone does not imply a better reply.
Treat each row independently. Do not discuss ratings with other raters.
Do not change pair_id or the message/reply columns. Leave notes in the notes column.
Return the completed CSV to the study organizer; do not share the private key.
'''


def csv_write(path,rows):
    if not rows:raise ValueError('No rows to write')
    with path.open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def sample_ids(records,n,seed):
    if n<1 or n>len(records):raise ValueError(f'Requested {n} conversations; {len(records)} available')
    strata=defaultdict(list)
    for i,r in records.items():strata[(r['emotion'],int(r['intensity']))].append(i)
    keys=sorted(strata);quotas={k:n*len(strata[k])/len(records) for k in keys}
    counts={k:int(quotas[k]) for k in keys}
    for k in sorted(keys,key=lambda k: (-(quotas[k]-counts[k]),k))[:n-sum(counts.values())]:counts[k]+=1
    rng=np.random.default_rng(seed)
    return sorted(i for k in keys for i in rng.permutation(sorted(strata[k]))[:counts[k]])


def build(args):
    if args.raters<2:raise ValueError('Use at least two raters')
    path=STAGE2/args.split/'generations.jsonl';gens=read_jsonl(path);unique(gens)
    frozen=json.loads((STAGE2/'frozen_config.json').read_text())
    chosen={}
    for g in gens:
        cond=g['condition'];lookup='random' if cond.startswith('random_') else cond
        if lookup in frozen['alpha'] and g['alpha']==frozen['alpha'][lookup]:
            if (cond,g['id']) in chosen:raise ValueError('Duplicate frozen generation')
            chosen[(cond,g['id'])]=g
    comparisons=[]
    if args.comparisons:
        for value in args.comparisons:
            pair=value.split(':')
            if len(pair)!=2 or pair[0]==pair[1]:raise ValueError('Comparison syntax: condition:reference')
            comparisons.append(tuple(pair))
    else:comparisons=[(c,'none') for c in args.conditions]
    if len(set(comparisons))!=len(comparisons):raise ValueError('Duplicate comparisons')
    needed={c for pair in comparisons for c in pair}
    available={c:{i for cc,i in chosen if cc==c} for c in needed}
    if any(not ids for ids in available.values()):raise ValueError(f'Missing conditions: {available.keys()}')
    # Require complete matched inputs rather than silently sampling a favorable subset.
    sets=list(available.values())
    if any(ids!=sets[0] for ids in sets):raise ValueError('Incomplete paired generations; finish generation first')
    records={i:chosen[(sorted(needed)[0],i)] for i in sets[0]}
    ids=sample_ids(records,args.n,args.seed)
    config={'version':2,'split':args.split,'comparisons':comparisons,'ids':ids,'raters':args.raters,
            'seed':args.seed,'source_sha256':file_digest(path),'instructions':INSTRUCTIONS}
    folder=STAGE2/args.folder
    lock_config(folder/'study_config.json',config,[folder/'key.csv'])
    if (folder/'key.csv').exists():
        if not all((folder/f'sheet_rater{r+1}.csv').exists() for r in range(args.raters)):raise ValueError('Partial study output; use a new --folder')
        print('Existing identical study preserved:',folder);return
    (folder/'ratings').mkdir(exist_ok=True)
    rng=np.random.default_rng(args.seed);key=[];sheets=[]
    for cond,ref in comparisons:
        for i in ids:
            g,b=chosen[(cond,i)],chosen[(ref,i)]
            if g['seeker']!=b['seeker']:raise ValueError('Mismatched messages')
            flip=bool(rng.integers(0,2));a,b=(b,g) if flip else (g,b);pid=f'P{len(key):04d}'
            key.append({'pair_id':pid,'id':i,'condition':cond,'reference':ref,'condition_is':'B' if flip else 'A',
                        'condition_alpha':g['alpha'],'reference_alpha':chosen[(ref,i)]['alpha']})
            sheets.append({'pair_id':pid,'seeker_message':g['seeker'],'reply_A':a['response'],'reply_B':b['response'],
                           **{f'{s}_{side}':'' for s in SCORES for side in 'AB'},'preference':'','notes':''})
    csv_write(folder/'key.csv',key)
    for r in range(args.raters):
        order=np.random.default_rng(args.seed+100+r).permutation(len(sheets))
        csv_write(folder/f'sheet_rater{r+1}.csv',[sheets[i] for i in order])
    (folder/'INSTRUCTIONS.txt').write_text(INSTRUCTIONS)
    print(f'{len(ids)} conversations; {len(sheets)} pairs x {args.raters} raters = {len(sheets)*args.raters} ratings -> {folder}')


def krippendorff(matrix,ordinal=True):
    units=[[v for v in matrix[:,u] if np.isfinite(v)] for u in range(matrix.shape[1])]
    units=[u for u in units if len(u)>=2]
    pool=[v for u in units for v in u];n=len(pool)
    if n<2 or len(set(pool))<2:return None
    counts=Counter(pool);rank={};cum=0
    for v in sorted(counts):rank[v]=cum+(counts[v]-1)/2;cum+=counts[v]
    def dist(a,b):return (rank[a]-rank[b])**2 if ordinal else float(a!=b)
    observed=sum(sum(dist(a,b) for i,a in enumerate(u) for j,b in enumerate(u) if i!=j)/(len(u)-1) for u in units)/n
    # Compute expected disagreement by category counts, not quadratic in all ratings.
    expected=sum(counts[a]*counts[b]*dist(a,b) for a in counts for b in counts)/(n*(n-1))
    return float(1-observed/expected) if expected else None


def score(args):
    folder=STAGE2/args.folder;study=json.loads((folder/'study_config.json').read_text())
    key={r['pair_id']:r for r in csv.DictReader(io.StringIO((folder/'key.csv').read_text()))}
    raters={};rows=[]
    for path in sorted((folder/'ratings').glob('*.csv')):
        sheet={}
        for r in csv.DictReader(io.StringIO(path.read_text())):
            pid=r['pair_id']
            if pid not in key or pid in sheet:raise ValueError(f'Unknown/duplicate pair {pid} in {path}')
            empty=all(not r.get(f'{s}_{side}','').strip() for s in SCORES for side in 'AB') and not r.get('preference','').strip()
            if empty:continue
            if any(not r.get(f'{s}_{side}','').strip() for s in SCORES for side in 'AB'):raise ValueError(f'Partial rating: {path} {pid}')
            for s in SCORES:
                for side in 'AB':
                    value=float(r[f'{s}_{side}'])
                    if not value.is_integer() or not 1<=value<=5:raise ValueError(f'Invalid rating: {path} {pid}')
            pref=r['preference'].strip().upper()
            if pref not in ['A','B','TIE']:raise ValueError(f'Invalid preference: {path} {pid}')
            sheet[pid]=r;k=key[pid];a=k['condition_is'];b='B' if a=='A' else 'A'
            rows.append({'rater':path.stem,'pair_id':pid,'id':k['id'],'condition':k['condition'],'reference':k['reference'],
                **{f'{s}_condition':float(r[f'{s}_{a}']) for s in SCORES},
                **{f'{s}_reference':float(r[f'{s}_{b}']) for s in SCORES},
                'outcome':'tie' if pref=='TIE' else 'win' if pref==a else 'loss'})
        raters[path.stem]=sheet
    if not rows:raise ValueError('No completed ratings')
    counts=Counter(r['pair_id'] for r in rows)
    complete=len(raters)==study['raters'] and all(counts[p]==study['raters'] for p in key)
    if not complete and not args.allow_partial:raise ValueError('Ratings incomplete; return all sheets or use --allow-partial for interim summaries')
    out={'complete':complete,'raters':list(raters),'comparisons':{},'notes':'Confidence intervals resample conversations after averaging rater differences. No causal mediation claim.'}
    for cond,ref in sorted({(r['condition'],r['reference']) for r in rows}):
        group=[r for r in rows if (r['condition'],r['reference'])==(cond,ref)]
        ids=sorted({r['id'] for r in group});summary={'n_conversations':len(ids),'n_ratings':len(group),'rating_win_tie_loss':dict(Counter(r['outcome'] for r in group))}
        for s in SCORES:
            d=[np.mean([r[f'{s}_condition']-r[f'{s}_reference'] for r in group if r['id']==i]) for i in ids]
            summary[s]=paired_mean(d,args.bootstrap,args.seed)
            summary[s]['condition_mean']=float(np.mean([np.mean([r[f'{s}_condition'] for r in group if r['id']==i]) for i in ids]))
            summary[s]['reference_mean']=float(np.mean([np.mean([r[f'{s}_reference'] for r in group if r['id']==i]) for i in ids]))
            if study['split']=='validation' and len(d)>1:
                sd=float(np.std(d,ddof=1));z=NormalDist().inv_cdf(1-args.alpha/2)+NormalDist().inv_cdf(args.power)
                summary[s]['pilot_power_plan']={'paired_difference_sd':sd,'minimum_effect':args.minimum_effect,
                    'approximate_required_conversations':int(np.ceil((z*sd/args.minimum_effect)**2)),
                    'note':'Normal approximation for mean paired ratings; ignores uncertainty in pilot SD. Increase for multiplicity or small samples.'}
        preference=[np.mean([{'win':1.,'tie':.5,'loss':0.}[r['outcome']] for r in group if r['id']==i])-.5 for i in ids]
        summary['preference_above_half']=paired_mean(preference,args.bootstrap,args.seed)
        out['comparisons'][f'{cond}:{ref}']=summary
    # Holm family: empathy across the predeclared comparisons.
    names=list(out['comparisons']);ps=[out['comparisons'][n]['empathy']['p_permutation'] or 1. for n in names]
    running=0.
    for rank,j in enumerate(np.argsort(ps)):
        running=max(running,min(1.,ps[j]*(len(ps)-rank)))
        out['comparisons'][names[j]]['empathy']['p_holm']=running
    pids=sorted(key);agreement={}
    for s in SCORES:
        matrix=np.array([[float(raters[n][p][f'{s}_{side}']) if p in raters[n] else np.nan for p in pids for side in 'AB'] for n in raters])
        kappas=[]
        for i in range(len(matrix)):
            for j in range(i):
                ok=np.isfinite(matrix[i])&np.isfinite(matrix[j])
                if ok.sum()>1:
                    value=cohen_kappa_score(matrix[i,ok],matrix[j,ok],weights='quadratic')
                    if np.isfinite(value):kappas.append(float(value))
        agreement[s]={'krippendorff_alpha_ordinal':krippendorff(matrix),'mean_weighted_kappa':float(np.mean(kappas)) if kappas else None}
    prefs=np.array([[{'A':0,'B':1,'TIE':2}.get(raters[n].get(p,{}).get('preference','').strip().upper(),np.nan) for p in pids] for n in raters])
    agreement['preference']={'krippendorff_alpha_nominal':krippendorff(prefs,False)}
    out['agreement']=agreement
    # Average repeated appearances within rater, then average raters for each response.
    judge_path=STAGE2/study['split']/'judgments_pointwise.jsonl'
    judge={(r['id'],r['condition']):r for r in read_jsonl(judge_path)} if judge_path.exists() else {}
    correlations={}
    for s in SCORES:
        by_rater=defaultdict(list)
        for r in rows:
            by_rater[(r['rater'],r['id'],r['condition'])].append(r[f'{s}_condition'])
            by_rater[(r['rater'],r['id'],r['reference'])].append(r[f'{s}_reference'])
        response=defaultdict(list)
        for (_,i,c),vals in by_rater.items():response[(i,c)].append(float(np.mean(vals)))
        pairs=[(float(np.mean(v)),judge[k][s]) for k,v in response.items() if k in judge and judge[k].get(s) is not None]
        correlations[s]={'n_unique_responses':len(pairs),'spearman':float(spearmanr(*zip(*pairs)).statistic) if len(pairs)>2 and all(np.std(v)>0 for v in zip(*pairs)) else None}
    out['judge_vs_human']=correlations
    write_json(folder/'summary.json',out);csv_write(folder/'unblinded.csv',rows)
    print(json.dumps(out['comparisons'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build');b.add_argument('--split',choices=['validation','test'],default='test')
    b.add_argument('--n',type=int,default=100);b.add_argument('--raters',type=int,default=3)
    b.add_argument('--comparisons',nargs='+',default=None)
    b.add_argument('--conditions',nargs='+',default=['category_predicted','prompt_gt','random_0'],help='Legacy shorthand: each condition vs none; --comparisons overrides')
    b.add_argument('--folder',default='human_eval');b.add_argument('--seed',type=int,default=42)
    s=sub.add_parser('score');s.add_argument('--folder',default='human_eval');s.add_argument('--allow-partial',action='store_true')
    s.add_argument('--bootstrap',type=int,default=5000);s.add_argument('--seed',type=int,default=42)
    s.add_argument('--minimum-effect',type=float,default=.3);s.add_argument('--power',type=float,default=.8);s.add_argument('--alpha',type=float,default=.05)
    a=p.parse_args()
    if a.cmd=='score' and (a.minimum_effect<=0 or not 0<a.power<1 or not 0<a.alpha<1):p.error('Invalid power-analysis parameters')
    build(a) if a.cmd=='build' else score(a)
