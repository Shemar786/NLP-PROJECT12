"""Native Dutch, conversation-disjoint EmoTwiCS technical baseline.

Uses the release's date/time train/test split; validation comes only from train.
This is an utterance-only lexical baseline, not a trajectory or SAE experiment.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse,json,hashlib,time,csv,re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import f1_score,recall_score,mean_absolute_error
from run_baselines import safe_r,ccc

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/emotwics'
OUT=ROOT/'results/emotwics'

def load_rows():
    corpus=json.loads((DATA/'full_dataset/emotwics_full_corpus.json').read_text())
    ids=[c['id'] for c in corpus]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate conversation IDs')
    rows=[];skipped=Counter();companies=Counter();labels=Counter();arousal=Counter()
    for c in corpus:
        companies[c['company']]+=1
        for j,t in enumerate(c['turns']):
            if not t['is_made_by_customer']:continue
            e=t.get('emotions')
            text=' '.join(a['text'].strip() for a in t['tweets']).strip()
            if not e:skipped['missing_annotation']+=1;continue
            if not text:skipped['empty_text']+=1;continue
            for dimension in ['arousal','valence','dominance']:
                if not isinstance(e[dimension],(int,float)) or not 1<=e[dimension]<=5:
                    raise ValueError(f'Invalid {dimension}: conversation {c["id"]}, turn {j}')
            clusters=e['emo_clusters']
            if not clusters:raise ValueError('No cluster labels')
            if any(not isinstance(k,str) for k in clusters):raise ValueError('Invalid cluster')
            labels.update(set(clusters));arousal[e['arousal']]+=1
            rows.append({'id':f'{c["id"]}:{j}','conversation_id':c['id'],'turn_index':j,'company':c['company'],'text':text,'labels':sorted(set(clusters)),'arousal':e['arousal']})
    train=json.loads((DATA/'ml_baseline_splits/date_time/stratifiedComp_time_train.json').read_text())
    test=json.loads((DATA/'ml_baseline_splits/date_time/stratifiedComp_time_test.json').read_text())
    train_ids={c['id'] for c in train};test_ids={c['id'] for c in test}
    assert not train_ids&test_ids and train_ids|test_ids==set(ids)
    # Verify that split files describe exactly the same released conversations.
    full={c['id']:c for c in corpus}
    assert all(c==full[c['id']] for c in train+test)
    audit={'raw_conversations':len(corpus),'customer_turn_examples':len(rows),'skipped':dict(skipped),'company_conversation_counts':dict(companies),'cluster_turn_counts':dict(labels),'arousal_turn_counts':dict(arousal),'official_train_conversations':len(train_ids),'official_test_conversations':len(test_ids),'participant_ids_available':False,'language':'Dutch','unit':'customer turn, tweet texts concatenated; no future/operator reply text'}
    return rows,train_ids,test_ids,audit

def category_metrics(y,p):
    return {'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'micro_f1':float(f1_score(y,p,average='micro',zero_division=0)),'macro_recall':float(recall_score(y,p,average='macro',zero_division=0)),'exact_match':float(np.mean(np.all(y==p,axis=1)))}

def intensity_metrics(y,p):
    return {'pearson':safe_r(y,p),'ccc':ccc(y,p),'mae':float(mean_absolute_error(y,p))}

def fit_binary(a,y,b,c,C):
    vp=[];tp=[]
    for j in range(y.shape[1]):
        if len(np.unique(y[:,j]))<2:
            vp.append(np.repeat(float(y[0,j]),b.shape[0]));tp.append(np.repeat(float(y[0,j]),c.shape[0]))
        else:
            model=LogisticRegression(C=C,class_weight='balanced',max_iter=1500,solver='liblinear').fit(a,y[:,j])
            vp.append(model.predict_proba(b)[:,1]);tp.append(model.predict_proba(c)[:,1])
    return np.stack(vp,axis=1),np.stack(tp,axis=1)

def main(args):
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    rows,official_train,test_ids,audit=load_rows()
    tr_ids,va_ids=train_test_split(sorted(official_train),test_size=.2,random_state=args.seed)
    split_ids={'train':tr_ids,'validation':va_ids,'test':sorted(test_ids)}
    split_sets={k:set(v) for k,v in split_ids.items()}
    ix={k:np.array([i for i,r in enumerate(rows) if r['conversation_id'] in v]) for k,v in split_sets.items()}
    assert not set(tr_ids)&set(va_ids) and not (set(tr_ids)|set(va_ids))&test_ids
    norm=lambda s:re.sub(r'\s+',' ',s.lower()).strip()
    texts={k:{norm(rows[i]['text']) for i in idx} for k,idx in ix.items()}
    audit['exact_normalized_text_overlap']={f'{a}_{b}':len(texts[a]&texts[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    audit['split_turn_counts']={k:len(v) for k,v in ix.items()}
    audit['split_conversation_counts']={k:len(v) for k,v in split_ids.items()}
    audit['seed']=args.seed
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    (OUT/'splits.json').write_text(json.dumps(split_ids,indent=2))
    (OUT/'processed.json').write_text(json.dumps(rows,ensure_ascii=False))
    manifest={'source_url':'https://lt3.ugent.be/resources/emotwics/','release':'EmoTwiCS_v1.zip','archive_sha256':hashlib.sha256((DATA/'EmoTwiCS_v1.zip').read_bytes()).hexdigest(),'full_corpus_sha256':hashlib.sha256((DATA/'full_dataset/emotwics_full_corpus.json').read_bytes()).hexdigest(),'license':'CC BY-NC-SA 4.0','split':'official date_time train/test; seeded 20% of official train held out for validation'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(audit,indent=2,ensure_ascii=False),flush=True)
    if args.audit_only:return
    labels=sorted(audit['cluster_turn_counts']);Y=np.array([[int(k in r['labels']) for k in labels] for r in rows]);Z=np.array([r['arousal'] for r in rows],dtype=float)
    tr,va,te=[ix[k] for k in ['train','validation','test']]
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True,dtype=np.float32)
    a=vectorizer.fit_transform([rows[i]['text'] for i in tr]);b=vectorizer.transform([rows[i]['text'] for i in va]);c=vectorizer.transform([rows[i]['text'] for i in te])
    best=None
    for C in [.1,1.,10.]:
        vp,tp=fit_binary(a,Y[tr],b,c,C)
        # Per-label threshold on validation only; deterministic lowest threshold tie.
        thresholds=[]
        for j in range(len(labels)):
            thresholds.append(max([.2,.35,.5,.65,.8],key=lambda t:f1_score(Y[va,j],vp[:,j]>=t,zero_division=0)))
        score=category_metrics(Y[va],vp>=thresholds)['macro_f1']
        if best is None or score>best[0]:best=(score,C,thresholds,tp)
        print('category validation',C,score,flush=True)
    score,C,thresholds,tp=best;p=(tp>=thresholds).astype(int)
    constant=np.tile((Y[tr].mean(0)>=.5).astype(int),(len(te),1))
    candidates=[]
    for alpha in [.1,1.,10.,100.]:
        m=Ridge(alpha=alpha,solver='lsqr').fit(a,Z[tr]);v=np.clip(m.predict(b),1,5)
        candidates.append((mean_absolute_error(Z[va],v),alpha,m))
    _,alpha,m=min(candidates,key=lambda x:x[0]);ip=np.clip(m.predict(c),1,5)
    mean=np.repeat(Z[tr].mean(),len(te));median=np.repeat(np.median(Z[tr]),len(te))
    per_label={k:{'test_positive_turns':int(Y[te,j].sum()),'f1':float(f1_score(Y[te,j],p[:,j],zero_division=0)),'recall':float(recall_score(Y[te,j],p[:,j],zero_division=0)),'threshold':thresholds[j]} for j,k in enumerate(labels)}
    metrics={'status':'completed lexical baseline','seed':args.seed,'labels':labels,'category':{'char_tfidf':category_metrics(Y[te],p),'train_prevalence_constant':category_metrics(Y[te],constant),'C':C,'validation_macro_f1':score,'per_label':per_label},'arousal':{'ridge':intensity_metrics(Z[te],ip),'train_mean':intensity_metrics(Z[te],mean),'train_median':intensity_metrics(Z[te],median),'alpha':alpha},'elapsed_seconds':time.perf_counter()-start,'vocabulary_size':len(vectorizer.vocabulary_),'limitations':['utterance-only text: no explicit trajectory modeling','arousal is not interchangeable with ESConv initial intensity','common anonymized utterances can overlap across conversation-disjoint splits','single official temporal test split; not directly comparable to published neural baselines']}
    novel=np.array([norm(rows[i]['text']) not in texts['train']|texts['validation'] for i in te])
    if novel.any():metrics['unseen_text_sensitivity']={'test_turns':int(novel.sum()),'category':category_metrics(Y[te][novel],p[novel]),'arousal':intensity_metrics(Z[te][novel],ip[novel])}
    # Bootstrap conversations, retaining every selected conversation's customer turns.
    rng=np.random.default_rng(314159);groups={k:np.where(np.array([rows[i]['conversation_id'] for i in te])==k)[0] for k in test_ids};keys=sorted(groups);f1s=[];cccs=[]
    for _ in range(args.bootstrap):
        selected=np.concatenate([groups[k] for k in rng.choice(keys,len(keys),replace=True)])
        f1s.append(category_metrics(Y[te][selected],p[selected])['macro_f1']);cccs.append(ccc(Z[te][selected],ip[selected]))
    metrics['conversation_bootstrap_95']={'macro_f1':list(map(float,np.percentile(f1s,[2.5,97.5]))),'arousal_ccc':list(map(float,np.percentile(cccs,[2.5,97.5]))),'samples':args.bootstrap}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False))
    with open(OUT/'test_predictions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['example_id','conversation_id','gold_clusters','predicted_clusters','gold_arousal','predicted_arousal']);w.writeheader()
        for n,i in enumerate(te):w.writerow({'example_id':rows[i]['id'],'conversation_id':rows[i]['conversation_id'],'gold_clusters':'|'.join(rows[i]['labels']),'predicted_clusters':'|'.join(k for j,k in enumerate(labels) if p[n,j]),'gold_arousal':Z[i],'predicted_arousal':float(ip[n])})
    print(json.dumps(metrics,indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--audit-only',action='store_true');parser.add_argument('--bootstrap',type=int,default=1000)
    main(parser.parse_args())
