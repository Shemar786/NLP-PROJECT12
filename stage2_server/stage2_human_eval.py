"""Stage 2d: blind pairwise human evaluation.

build: one sheet per rater with (condition vs. no intervention) pairs for the primary conditions, A/B order
       randomized per pair, condition names hidden (key.csv holds the mapping; do not share it with raters).
       Raters fill 1-5 empathy/appropriateness/helpfulness/coherence for A and B and preference A/B/tie.
score: unblinds the filled sheets (human_eval/ratings/*.csv), reports per-condition means and win/tie/loss,
       inter-rater agreement (quadratic-weighted Cohen's kappa per rater pair, Krippendorff's ordinal alpha),
       and judge-human agreement (Spearman on per-response scores, preference agreement).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,json,itertools
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from emotion_common import STAGE2,write_json
from stage2_protocol import unique_records,atomic_json,sha256

SCORES=['empathy','appropriateness','helpfulness','coherence']
FOLDER=STAGE2/'human_eval'
INSTRUCTIONS='''Each row shows a message from a person seeking emotional support and two candidate replies (A and B).
Rate each reply 1-5 on:
  empathy         - recognizes and acknowledges the person's emotional state
  appropriateness - fits the person's situation and context
  helpfulness     - offers relevant, feasible support
  coherence       - fluent, on-topic, not repetitive
Then choose the better reply overall: A, B, or tie. Stronger emotional wording alone does not make a reply better.
Judge each row independently; reply order is random.
'''

def build(args):
    if (FOLDER/'key.csv').exists():
        meta=json.loads((FOLDER/'build_manifest.json').read_text())
        if meta['generations_sha256']!=sha256(STAGE2/'test/generations.jsonl') or meta['raters']!=args.raters or meta['conditions']!=args.conditions or meta['seed']!=args.seed:raise ValueError('Human-evaluation inputs changed; refusing to overwrite sheets')
        if not all((FOLDER/f'sheet_rater{r+1}.csv').exists() for r in range(args.raters)):raise ValueError('Human sheets incomplete; inspect folder before rebuilding')
        print('Existing human evaluation sheets preserved');return
    config=json.loads((STAGE2/'test/generation_config.json').read_text())
    gens=unique_records(STAGE2/'test/generations.jsonl',lambda r:(r['condition'],r['alpha'],r['id']),config['protocol_sha256'])
    base={g['id']:g for g in gens if g['condition']=='none'}
    pairs=[g for g in gens if g['condition'] in args.conditions and g['id'] in base]
    if len(base)!=len(config['sample_ids']) or len(pairs)!=len(base)*len(args.conditions):raise ValueError('Missing responses for planned human comparisons')
    rng=np.random.default_rng(args.seed);rng.shuffle(pairs);FOLDER.mkdir(parents=True,exist_ok=True);(FOLDER/'ratings').mkdir(exist_ok=True)
    key=[];sheet=[]
    for n,g in enumerate(pairs):
        pid=f'P{n:04d}';flip=bool(rng.integers(0,2));a,b=(base[g['id']],g) if flip else (g,base[g['id']])
        key.append({'pair_id':pid,'id':g['id'],'condition':g['condition'],'alpha':g['alpha'],'condition_is':'B' if flip else 'A'})
        sheet.append({'pair_id':pid,'seeker_message':g['seeker'],'reply_A':a['response'],'reply_B':b['response'],
                      **{f'{s}_A':'' for s in SCORES},**{f'{s}_B':'' for s in SCORES},'preference':''})
    with open(FOLDER/'key.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(key[0]));w.writeheader();w.writerows(key)
    for r in range(args.raters):
        with open(FOLDER/f'sheet_rater{r+1}.csv','w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(sheet[0]));w.writeheader();w.writerows(sheet)
    (FOLDER/'INSTRUCTIONS.txt').write_text(INSTRUCTIONS)
    atomic_json(FOLDER/'build_manifest.json',{'status':'awaiting_actual_human_ratings','generations_sha256':sha256(STAGE2/'test/generations.jsonl'),
        'raters':args.raters,'conditions':args.conditions,'seed':args.seed,'pairs_per_rater':len(sheet)})
    print(f'{len(sheet)} pairs x {args.raters} raters -> {FOLDER}. Raters return filled sheets as human_eval/ratings/<rater>.csv')

def krippendorff_ordinal(matrix):
    """matrix: raters x units with np.nan for missing; ordinal distance on rank of values."""
    values=sorted({v for v in matrix.ravel() if np.isfinite(v)})
    if len(values)<2:return None
    counts=Counter(v for v in matrix.ravel() if np.isfinite(v));rank={};cum=0
    for v in values:rank[v]=cum+(counts[v]-1)/2;cum+=counts[v]
    def d(a,b):return (rank[a]-rank[b])**2
    units=[[v for v in matrix[:,u] if np.isfinite(v)] for u in range(matrix.shape[1])];units=[u for u in units if len(u)>=2]
    n=sum(len(u) for u in units)
    if n<2:return None
    do=sum(sum(d(a,b) for i,a in enumerate(u) for j,b in enumerate(u) if i!=j)/(len(u)-1) for u in units)/n
    pool=[v for u in units for v in u];de=sum(d(a,b) for i,a in enumerate(pool) for j,b in enumerate(pool) if i!=j)/(n*(n-1))
    return float(1-do/de) if de else None

def score(args):
    key={r['pair_id']:r for r in csv.DictReader(open(FOLDER/'key.csv'))}
    raters={}
    for path in sorted((FOLDER/'ratings').glob('*.csv')):
        records=list(csv.DictReader(open(path)))
        if len({r['pair_id'] for r in records})!=len(records):raise ValueError('Duplicate pair IDs in '+str(path))
        if any(r['pair_id'] not in key for r in records):raise ValueError('Unknown pair ID in '+str(path))
        raters[path.stem]={r['pair_id']:r for r in records}
    if not raters:raise FileNotFoundError('No filled sheets in '+str(FOLDER/'ratings'))
    def num(x):
        if x is None or not x.strip():return np.nan
        v=float(x)
        if not np.isfinite(v) or v!=int(v) or not 1<=v<=5:raise ValueError('Human scores must be integers from 1 to 5')
        return v
    rows=[]
    for rater,sheet in raters.items():
        for pid,r in sheet.items():
            k=key[pid];c,b=('A','B') if k['condition_is']=='A' else ('B','A');pref=r['preference'].strip().upper()
            if pref not in ('','A','B','TIE'):raise ValueError('Human preference must be A, B, or tie')
            rows.append({'rater':rater,'pair_id':pid,'id':k['id'],'condition':k['condition'],**{f'{s}_cond':num(r[f'{s}_{c}']) for s in SCORES},**{f'{s}_none':num(r[f'{s}_{b}']) for s in SCORES},
                         'outcome':'tie' if pref=='TIE' else 'win' if pref==c else 'loss' if pref in ('A','B') else None})
    out={'raters':list(raters),'conditions':{}}
    for cond in sorted({r['condition'] for r in rows}):
        rs=[r for r in rows if r['condition']==cond]
        out['conditions'][cond]={'pairs':len({r['pair_id'] for r in rs}),'win_tie_loss':dict(Counter(r['outcome'] for r in rs if r['outcome'])),
            **{s:{'condition':float(np.nanmean([r[f'{s}_cond'] for r in rs])),'none':float(np.nanmean([r[f'{s}_none'] for r in rs]))} for s in SCORES}}
    agreement={}
    pids=sorted(key);names=list(raters)
    for s in SCORES:
        m=np.array([[num(raters[n].get(p,{}).get(f'{s}_{x}')) for p in pids for x in 'AB'] for n in names])
        kappas=[]
        for i,j in itertools.combinations(range(len(names)),2):
            ok=np.isfinite(m[i])&np.isfinite(m[j])
            if ok.sum()>1:kappas.append(cohen_kappa_score(m[i][ok].astype(int),m[j][ok].astype(int),weights='quadratic'))
        agreement[s]={'krippendorff_alpha_ordinal':krippendorff_ordinal(m),'mean_pairwise_weighted_kappa':float(np.mean(kappas)) if kappas else None}
    prefs=np.array([[{'A':0,'B':2,'TIE':1}.get(raters[n].get(p,{}).get('preference','').strip().upper(),np.nan) for p in pids] for n in names],float)
    agreement['preference']={'krippendorff_alpha_ordinal':krippendorff_ordinal(prefs)}
    out['inter_rater']=agreement
    # Judge validation: per-response mean human score vs. judge score; pairwise preference agreement.
    point={}
    for line in (STAGE2/'test/judgments_pointwise.jsonl').read_text().splitlines() if (STAGE2/'test/judgments_pointwise.jsonl').exists() else []:
        r=json.loads(line);point[(r['id'],r['condition'])]=r
    judge={}
    for s in SCORES:
        h=[];j=[]
        for r in rows:
            for side,cond in [('cond',r['condition']),('none','none')]:
                jr=point.get((r['id'],cond))
                if jr and jr.get(s) is not None and np.isfinite(r[f'{s}_{side}']):h.append(r[f'{s}_{side}']);j.append(jr[s])
        judge[s]={'n':len(h),'spearman':float(spearmanr(h,j).statistic) if len(h)>2 and np.std(h)>0 and np.std(j)>0 else None}
    pair={}
    if (STAGE2/'test/judgments_pairwise.jsonl').exists():
        for line in (STAGE2/'test/judgments_pairwise.jsonl').read_text().splitlines():
            r=json.loads(line);pair[(r['id'],r['condition'])]=r.get('overall')
    agree=[r['outcome']==pair[(r['id'],r['condition'])] for r in rows if r['outcome'] and pair.get((r['id'],r['condition']))]
    judge['preference_agreement']={'n':len(agree),'rate':float(np.mean(agree)) if agree else None}
    out['judge_vs_human']=judge
    write_json(FOLDER/'summary.json',out)
    with open(FOLDER/'unblinded.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(out['conditions'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build');b.add_argument('--conditions',nargs='+',default=['category_predicted','intensity','combined','prompt_gt','random_0'])
    b.add_argument('--raters',type=int,default=2);b.add_argument('--seed',type=int,default=42)
    sub.add_parser('score')
    a=p.parse_args();build(a) if a.cmd=='build' else score(a)
