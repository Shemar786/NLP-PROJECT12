"""Reproducible ESConv conversation-level CPU pilot; no LLM or SAE claims."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json, re, hashlib, csv, time, platform
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, recall_score, mean_absolute_error, confusion_matrix
import sklearn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'; OUT.mkdir(exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
MASK = re.compile(r'\b(?:anxious|anxiety|angry|anger|sad|sadness|depressed|depression|disgust|disgusted|fear|fearful|afraid|ashamed|shame)\b', re.I)
def norm(s): return re.sub(r'\s+', ' ', s.lower()).strip()
def safe_r(y, p):
    return float(pearsonr(y,p).statistic) if np.std(y)>1e-10 and np.std(p)>1e-10 else None
def ccc(y,p):
    y=np.array(y);p=np.array(p)
    den=np.var(y)+np.var(p)+(np.mean(y)-np.mean(p))**2
    return float(2*np.mean((y-y.mean())*(p-p.mean()))/den) if den else None
def cm(y,p,labels):
    return {'macro_f1':float(f1_score(y,p,labels=labels,average='macro',zero_division=0)), 'uar':float(recall_score(y,p,labels=labels,average='macro',zero_division=0))}
def rm(y,p): return {'pearson':safe_r(y,p),'ccc':ccc(y,p),'mae':float(mean_absolute_error(y,p))}
def writecsv(path, rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def vectorize(train,val,test):
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
    return v.fit_transform(train),v.transform(val),v.transform(test)
def bootstrap(y,p,labels):
    rng=np.random.default_rng(314159); vals=[]
    groups=[np.where(y==k)[0] for k in labels]
    for _ in range(1000):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        vals.append(cm(y[idx],p[idx],labels)['macro_f1'])
    return list(map(float,np.percentile(vals,[2.5,97.5])))

def main():
    started=time.perf_counter()
    data=json.loads((ROOT/'data/ESConv.json').read_text())
    rows=[];seen=set();duplicates=[];empty=0;invalid=0
    for i,c in enumerate(data):
        opening=[]
        for t in c['dialog']:
            if t['speaker']=='supporter': break
            if t['speaker']=='seeker': opening.append(t.get('content',t.get('text','')))
        situation=c.get('situation','').strip(); opening=' '.join(opening).strip()
        text=situation+'\n'+opening
        if not norm(text): empty+=1;continue
        key=norm(text)
        if key in seen: duplicates.append(i);continue
        seen.add(key)
        raw=c.get('survey_score',{}).get('seeker',{}).get('initial_emotion_intensity')
        try: intensity=float(raw)
        except (TypeError,ValueError): intensity=None
        if intensity is not None and (not 1<=intensity<=5 or intensity!=int(intensity)): invalid+=1;intensity=None
        rows.append({'id':i,'emotion':c['emotion_type'],'intensity':intensity,'situation':situation,'opening':opening,'text':text})
    all_counts=Counter(r['emotion'] for r in rows)
    all_rows=rows
    # Prespecified minimum of 20 per category for meaningful held-out support.
    rows=[r for r in all_rows if all_counts[r['emotion']]>=20]
    labels=sorted(set(r['emotion'] for r in rows))
    Y=np.array([r['emotion'] for r in rows]);Z=np.array([r['intensity'] if r['intensity'] is not None else np.nan for r in rows])
    assert len(seen)==len(all_rows)
    audit={'raw_conversations':len(data),'unique_inputs':len(all_rows),'retained_conversations':len(rows),'rare_categories_excluded':{k:v for k,v in all_counts.items() if v<20},'exact_duplicate_inputs_removed':len(duplicates),'removed_ids':duplicates,'empty_inputs':empty,'invalid_intensity':invalid,'valid_initial_intensity':int(np.isfinite(Z).sum()),'emotion_counts':dict(Counter(Y)),'intensity_counts':dict(Counter(str(int(z)) for z in Z if np.isfinite(z))),'initial_intensity_mean':float(np.nanmean(Z)),'initial_intensity_std':float(np.nanstd(Z)),'supporter_turns':sum(t['speaker']=='supporter' for c in data for t in c['dialog']),'seeker_turns':sum(t['speaker']=='seeker' for c in data for t in c['dialog']),'empty_openings':sum(not r['opening'] for r in rows),'word_length_median':float(np.median([len(r['text'].split()) for r in rows]))}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    results=[];splitlog={};primary={}
    for seed in SEEDS:
        tr,hold=train_test_split(np.arange(len(rows)),test_size=.30,random_state=seed,stratify=Y)
        va,te=train_test_split(hold,test_size=.50,random_state=seed,stratify=Y[hold])
        assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        splitlog[str(seed)]={s:[rows[i]['id'] for i in ix] for s,ix in [('train',tr),('validation',va),('test',te)]}
        d=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(tr),1)),Y[tr]);p=d.predict(np.zeros((len(te),1)))
        results.append({'seed':seed,'task':'category','variant':'majority','parameter':None,**cm(Y[te],p,labels)})
        for variant in ['combined','situation','opening','masked']:
            texts=[MASK.sub(' ',r['text']) if variant=='masked' else r['text'] if variant=='combined' else r[variant] for r in rows]
            a,b,c=vectorize([texts[i] for i in tr],[texts[i] for i in va],[texts[i] for i in te])
            candidates=[]
            for C in [.1,1.,10.]:
                m=LogisticRegression(C=C,class_weight='balanced',max_iter=1000,random_state=seed).fit(a,Y[tr])
                candidates.append((cm(Y[va],m.predict(b),labels)['macro_f1'],C,m))
            _,C,m=max(candidates,key=lambda x:x[0]);p=m.predict(c)
            results.append({'seed':seed,'task':'category','variant':variant,'parameter':C,**cm(Y[te],p,labels)})
            if seed==42 and variant=='combined':
                primary['classification_report']={label:{'test_count':int(sum(Y[te]==label)),'recall':float(recall_score(Y[te],p,labels=[label],average='macro',zero_division=0))} for label in labels}
                primary['macro_f1_bootstrap_95']=bootstrap(Y[te],p,labels)
                primary['confusion_matrix']=confusion_matrix(Y[te],p,labels=labels).tolist();primary['labels']=labels
                primary['split_sizes']={'train':len(tr),'validation':len(va),'test':len(te)}
                writecsv(OUT/'category_predictions_seed42.csv',[{'conversation_id':rows[i]['id'],'gold':Y[i],'predicted':pr} for i,pr in zip(te,p)])
            if variant=='combined':
                it=np.isfinite(Z[tr]);iv=np.isfinite(Z[va]);ie=np.isfinite(Z[te])
                mean=np.mean(Z[tr][it]);mp=np.repeat(mean,int(sum(ie)))
                results.append({'seed':seed,'task':'intensity','variant':'train_mean','parameter':None,**rm(Z[te][ie],mp)})
                medp=np.repeat(np.median(Z[tr][it]),int(sum(ie)))
                results.append({'seed':seed,'task':'intensity','variant':'train_median','parameter':None,**rm(Z[te][ie],medp)})
                cand=[]
                for alpha in [.1,1.,10.,100.]:
                    reg=Ridge(alpha=alpha,solver='lsqr').fit(a[it],Z[tr][it]);vp=np.clip(reg.predict(b[iv]),1,5)
                    cand.append((mean_absolute_error(Z[va][iv],vp),alpha,reg))
                _,alpha,reg=min(cand,key=lambda x:x[0]);rp=np.clip(reg.predict(c[ie]),1,5)
                results.append({'seed':seed,'task':'intensity','variant':'ridge','parameter':alpha,**rm(Z[te][ie],rp)})
                if seed==42:
                    gold=Z[te][ie];cats=Y[te][ie];within={}
                    gy=np.empty_like(gold);gp=np.empty_like(rp)
                    for lab in labels:
                        mask=cats==lab
                        gy[mask]=gold[mask]-gold[mask].mean();gp[mask]=rp[mask]-rp[mask].mean()
                        within[lab]={'n':int(sum(mask)),'pearson':safe_r(gold[mask],rp[mask]) if sum(mask)>=10 else None}
                    primary['within_emotion_intensity']=within;primary['demeaned_within_emotion_pearson']=safe_r(gy,gp)
                    primary['intensity_test_n']=len(gold)
                    rng=np.random.default_rng(271828);cv=[]
                    for _ in range(1000):
                        ix=rng.choice(len(gold),len(gold),replace=True);cv.append(ccc(gold[ix],rp[ix]))
                    primary['intensity_ccc_bootstrap_95']=list(map(float,np.percentile(cv,[2.5,97.5])))
                    writecsv(OUT/'intensity_predictions_seed42.csv',[{'conversation_id':rows[i]['id'],'emotion':Y[i],'gold':float(g),'predicted':float(p)} for i,g,p in zip(te[ie],gold,rp)])
        print('Completed split seed',seed,flush=True)
    summary={}
    for task in ['category','intensity']:
        summary[task]={}
        for variant in sorted(set(r['variant'] for r in results if r['task']==task)):
            sel=[r for r in results if r['task']==task and r['variant']==variant];met=['macro_f1','uar'] if task=='category' else ['pearson','ccc','mae']
            summary[task][variant]={k:{'mean':float(np.mean([r[k] for r in sel if r[k] is not None])),'std':float(np.std([r[k] for r in sel if r[k] is not None],ddof=1))} if any(r[k] is not None for r in sel) else None for k in met}
    # Emotion/intensity stratification is observational; not a causal test.
    from scipy.stats import f_oneway
    f=f_oneway(*[Z[(Y==lab)&np.isfinite(Z)] for lab in labels])
    primary['emotion_intensity_anova']={'F':float(f.statistic),'p':float(f.pvalue)}
    package={'audit':audit,'results':results,'summary':summary,'primary_seed42':primary,'runtime_seconds':time.perf_counter()-started,'environment':{'python':platform.python_version(),'platform':platform.platform(),'sklearn':sklearn.__version__,'numpy':np.__version__,'device':'CPU'},'protocol':{'seeds':SEEDS,'split':'70/15/15 stratified by emotion after exact duplicate input removal','input':'situation plus seeker turns before first supporter response','category_selection':'validation macro F1 over C 0.1 1 10; class balanced word 1-2gram TFIDF','regression_selection':'validation MAE over alpha 0.1 1 10 100; clipped 1-5','test_policy':'one evaluation per predeclared model and split; future selection may use validation only'}}
    (OUT/'metrics.json').write_text(json.dumps(package,indent=2,allow_nan=False))
    (OUT/'splits.json').write_text(json.dumps(splitlog,indent=2))
    (ROOT/'data/processed.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(summary,indent=2));print('runtime_seconds',package['runtime_seconds'])

if __name__=='__main__':main()
