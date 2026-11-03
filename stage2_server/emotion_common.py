"""Shared data loading, metrics, and probes for the Stage 1/2 Gemma Scope experiments.

ESConv: one conversation-level example (situation + opening seeker turns), single emotion label,
initial intensity 1-5, splits from results/splits.json (written by run_baselines.py).
EmoTwiCS: one customer turn, multilabel emotion clusters, arousal 1-5, official temporal split
with a training-only validation holdout (results/emotwics/{processed,splits}.json from run_emotwics.py).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json,re
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score,recall_score,mean_absolute_error
from run_baselines import safe_r,ccc,MASK

ROOT=Path(os.environ.get('EMOTION_PROJECT_ROOT',Path(__file__).resolve().parent)).resolve()
# EMOTION_RESULTS redirects Stage 1/2 outputs (e.g. for smoke tests); inputs always come from ROOT.
STAGE1=Path(os.environ.get('EMOTION_STAGE1',Path(os.environ.get('EMOTION_RESULTS',ROOT/'results'))/'stage1'))
STAGE2=Path(os.environ.get('EMOTION_STAGE2',Path(os.environ.get('EMOTION_RESULTS',ROOT/'results'))/'stage2'))
DATASETS=['esconv','emotwics']
SPLITS=['train','validation','test']
# Explicit Dutch emotion words, used only as a nuisance covariate (not exhaustive).
MASK_NL=re.compile(r'\b(?:boos|kwaad|woedend|razend|blij|gelukkig|dankbaar|bedankt|teleurgesteld|ontgoocheld|ongerust|nerveus|zenuwachtig|bang|angstig|gefrustreerd|geïrriteerd|geergerd|opgelucht|verdrietig|triest|jammer)\b',re.I)

class Dataset:
    """Aligned arrays for one corpus; Y is always multi-hot, y/single hold single-label strata."""
    def __init__(self,**kw):self.__dict__.update(kw)
    def __len__(self):return len(self.ids)
    def index(self,ids):
        pos={k:i for i,k in enumerate(self.ids)}
        return np.array([pos[str(i)] for i in ids])
    def split_indices(self,rows=None):
        split=self.split if rows is None else self.split[rows]
        return [np.where(split==k)[0] for k in SPLITS]

def load_dataset(name,seed=42):
    if name=='esconv':
        rows=json.loads((ROOT/'data/processed.json').read_text())
        raw=json.loads((ROOT/'data/ESConv.json').read_text())
        splits=json.loads((ROOT/'results/splits.json').read_text())[str(seed)]
        where={str(i):k for k,v in splits.items() for i in v}
        labels=sorted(set(r['emotion'] for r in rows))
        y=np.array([r['emotion'] for r in rows])
        return Dataset(name=name,multilabel=False,language='en',ids=np.array([str(r['id']) for r in rows]),texts=[r['text'] for r in rows],
            situations=[r['situation'] for r in rows],openings=[r['opening'] for r in rows],
            split=np.array([where.get(str(r['id']),'unused') for r in rows]),labels=labels,y=y,single=y.copy(),
            Y=np.array([[int(e==k) for k in labels] for e in y]),intensity=np.array([np.nan if r['intensity'] is None else r['intensity'] for r in rows],dtype=float),
            intensity_name='initial_intensity',topic=np.array([raw[r['id']]['problem_type'] for r in rows]),groups=np.array([str(r['id']) for r in rows]),
            lexicon=MASK,seed=seed)
    if name=='emotwics':
        folder=ROOT/'results/emotwics'
        rows=json.loads((folder/'processed.json').read_text())
        splits=json.loads((folder/'splits.json').read_text())
        if seed!=json.loads((folder/'audit.json').read_text()).get('seed',42):raise ValueError('EmoTwiCS splits were written with another seed; rerun run_emotwics.py --seed')
        where={c:k for k,v in splits.items() for c in v}
        labels=sorted(set(l for r in rows for l in r['labels']))
        Y=np.array([[int(k in r['labels']) for k in labels] for r in rows])
        single=np.array([r['labels'][0] if len(r['labels'])==1 else '' for r in rows])
        return Dataset(name=name,multilabel=True,language='nl',ids=np.array([r['id'] for r in rows]),texts=[r['text'] for r in rows],
            split=np.array([where[r['conversation_id']] for r in rows]),labels=labels,y=None,single=single,Y=Y,
            intensity=np.array([r['arousal'] for r in rows],dtype=float),intensity_name='arousal',topic=np.array([r['company'] for r in rows]),
            groups=np.array([str(r['conversation_id']) for r in rows]),lexicon=MASK_NL,seed=seed)
    raise ValueError('Unknown dataset '+name)

PER_EXAMPLE=['ids','texts','situations','openings','split','y','single','Y','intensity','topic','groups']

def subset(ds,rows):
    kw=dict(ds.__dict__)
    for k in PER_EXAMPLE:
        v=kw.get(k)
        if v is not None:kw[k]=v[rows] if isinstance(v,np.ndarray) else [v[i] for i in rows]
    return Dataset(**kw)

def aligned(dataset,manifest,seed=None):
    """Dataset rows in the order of the stage-1 activation matrices."""
    ds=load_dataset(dataset,manifest['split_seed'] if seed is None else seed)
    return subset(ds,ds.index(manifest['ids']))

def nuisance(ds,rows,topic=False):
    """Intercept, category indicators, log word count, explicit-emotion-word count (optionally topic)."""
    cols=[np.ones(len(rows))]
    Y=ds.Y[rows];cols.extend(Y[:,k] for k in range(Y.shape[1]) if ds.multilabel or k>0)
    cols.append(np.log1p([len(ds.texts[i].split()) for i in rows]));cols.append([len(ds.lexicon.findall(ds.texts[i])) for i in rows])
    if topic:
        values=sorted(set(ds.topic));cols.extend((ds.topic[rows]==v).astype(float) for v in values[1:])
    return np.column_stack(cols).astype(float)

# ---------- activations written by stage1_extract.py ----------

def stage1_dir(dataset):return STAGE1/dataset

def load_manifest(dataset):
    path=stage1_dir(dataset)/'manifest.json'
    if not path.exists():raise FileNotFoundError(f'{path} missing; run scripts/stage1_extract.sh first')
    manifest=json.loads(path.read_text())
    if manifest['status']!='collected':raise ValueError(f'{dataset} extraction is incomplete')
    return manifest

def load_features(dataset,layer,pooling):
    """pooling: sae_mean|sae_max|sae_frequency|sae_last (sparse CSR) or residual_mean|residual_last (dense)."""
    folder=stage1_dir(dataset)/f'layer_{layer}'
    if pooling.startswith('sae_'):return sparse.load_npz(folder/f'{pooling}.npz').tocsr()
    return np.load(folder/f'{pooling}.npy')

def load_token_stats(dataset,layer):
    with np.load(stage1_dir(dataset)/f'layer_{layer}/token_stats.npz') as s:
        n=float(s['tokens']);mean=s['sum']/n;var=np.maximum(s['sumsq']/n-mean**2,0)
        return {'mean':mean,'sd':np.sqrt(var),'frequency':s['active']/n,'active_mean':s['sum']/np.maximum(s['active'],1),'tokens':n}

def dense(X,cols=None):
    X=X if cols is None else X[:,cols]
    return X.toarray() if sparse.issparse(X) else np.asarray(X)

def active_columns(X,rows,min_frac=.005):
    frac=np.asarray((X[rows]>0).mean(0)).ravel()
    return np.where(frac>=min_frac)[0]

# ---------- metrics ----------

def category_metrics(ds,gold_rows,pred):
    """pred: label strings (single-label) or multi-hot matrix (multilabel)."""
    if ds.multilabel:
        y=ds.Y[gold_rows]
        return {'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'uar':float(recall_score(y,pred,average='macro',zero_division=0)),
                'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),'exact_match':float(np.mean(np.all(y==pred,axis=1)))}
    y=ds.y[gold_rows]
    return {'macro_f1':float(f1_score(y,pred,labels=ds.labels,average='macro',zero_division=0)),'uar':float(recall_score(y,pred,labels=ds.labels,average='macro',zero_division=0))}

def intensity_metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    rho=spearmanr(y,p).statistic if np.std(y)>1e-10 and np.std(p)>1e-10 else None
    return {'ccc':ccc(y,p),'pearson':safe_r(y,p),'spearman':None if rho is None else float(rho),'mae':float(mean_absolute_error(y,p))}

def bootstrap_ci(statistic,n,groups=None,samples=1000,seed=314159):
    """Percentile 95% CI; resamples whole groups (conversations) when given."""
    rng=np.random.default_rng(seed);values=[]
    if groups is None:members=[np.array([i]) for i in range(n)]
    else:
        _,inverse=np.unique(groups,return_inverse=True);members=[np.where(inverse==g)[0] for g in range(inverse.max()+1)]
    for _ in range(samples):
        idx=np.concatenate([members[g] for g in rng.integers(0,len(members),len(members))])
        v=statistic(idx)
        if v is not None and np.isfinite(v):values.append(v)
    return list(map(float,np.percentile(values,[2.5,97.5]))) if values else None

def bh(p):
    p=np.asarray(p,float);out=np.ones_like(p);ok=np.isfinite(p)
    if ok.sum()==0:return out
    q=p[ok];order=np.argsort(q);adj=np.minimum.accumulate((q[order]*len(q)/np.arange(1,len(q)+1))[::-1])[::-1]
    res=np.empty_like(adj);res[order]=np.minimum(adj,1);out[ok]=res;return out

# ---------- feature rankings (training rows only) ----------

def auroc_columns(X,positive):
    """One-vs-rest AUROC of every column of dense X (ties averaged)."""
    from scipy.stats import rankdata
    positive=np.asarray(positive,bool);n1=positive.sum();n0=len(positive)-n1
    if n1==0 or n0==0:return np.full(X.shape[1],np.nan)
    ranks=rankdata(X,axis=0)
    return (ranks[positive].sum(0)-n1*(n1+1)/2)/(n1*n0)

def category_ranking(ds,X,train):
    """F statistic per column (max over labels for multilabel); inactive columns get -inf."""
    from sklearn.feature_selection import f_classif
    import warnings
    scores=np.full(X.shape[1],-np.inf);cols=active_columns(X,train,min_frac=1e-9)
    if not len(cols):return scores
    Xa=dense(X[train],cols)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if ds.multilabel:f=np.nanmax(np.stack([f_classif(Xa,ds.Y[train,k])[0] for k in range(ds.Y.shape[1]) if 0<ds.Y[train,k].sum()<len(train)]),axis=0)
        else:f=f_classif(Xa,ds.y[train])[0]
    scores[cols]=np.nan_to_num(f,nan=-np.inf);return scores

def residualize(values,covariates,fit_rows):
    beta=np.linalg.lstsq(covariates[fit_rows],values[fit_rows],rcond=None)[0]
    return values-covariates@beta

def column_correlation(a,b):
    a=a-a.mean(0);b=b-b.mean()
    den=np.sqrt((a*a).sum(0)*(b*b).sum())
    return np.divide(b@a,den,out=np.zeros(a.shape[1]),where=den>1e-12)

def intensity_ranking(ds,X,train,topic=False):
    """|category/length/lexicon-adjusted correlation| with intensity on training rows."""
    rows=train[np.isfinite(ds.intensity[train])];scores=np.full(X.shape[1],-np.inf)
    cols=active_columns(X,rows)
    if not len(cols):return scores
    cov=nuisance(ds,rows,topic);fit=np.arange(len(rows))
    f=residualize(dense(X[rows],cols),cov,fit);z=residualize(ds.intensity[rows],cov,fit)
    scores[cols]=np.abs(column_correlation(f,z));return scores

# ---------- probes: settings chosen on validation, test evaluated once ----------

def category_model(C,multilabel,scale=True):
    clf=OneVsRestClassifier(LogisticRegression(C=C,class_weight='balanced',solver='liblinear',max_iter=2000)) if multilabel else LogisticRegression(C=C,class_weight='balanced',max_iter=3000,random_state=42)
    return make_pipeline(StandardScaler(),clf) if scale else clf

def matrix(X,cols):
    # Sparse lexical matrices stay sparse and unscaled; feature subsets become dense and standardized.
    return (X,False) if cols is None and sparse.issparse(X) else (dense(X,cols),True)

def fit_category(ds,X,idx,cols,Cs=(.01,.1,1.)):
    tr,va,te=idx;target=ds.Y if ds.multilabel else ds.y;best=None
    A,scale=matrix(X,cols)
    for C in Cs:
        m=category_model(C,ds.multilabel,scale).fit(A[tr],target[tr])
        s=category_metrics(ds,va,m.predict(A[va]))
        if best is None or s['macro_f1']>best[0]['macro_f1']:best=(s,C,m)
    s,C,m=best;pred=m.predict(A[te])
    return {'C':C,'validation':s,'test':category_metrics(ds,te,pred),'n_features':int(A.shape[1])},pred,m

def fit_intensity(ds,X,idx,cols,alphas=(1.,10.,100.,1000.)):
    tr,va,te=[i[np.isfinite(ds.intensity[i])] for i in idx];best=None
    A,scale=matrix(X,cols)
    for alpha in alphas:
        m=(make_pipeline(StandardScaler(),Ridge(alpha=alpha)) if scale else Ridge(alpha=alpha,solver='lsqr')).fit(A[tr],ds.intensity[tr])
        s=intensity_metrics(ds.intensity[va],np.clip(m.predict(A[va]),1,5))
        if best is None or s['mae']<best[0]['mae']:best=(s,alpha,m)
    s,alpha,m=best;pred=np.clip(m.predict(A[te]),1,5)
    return {'alpha':alpha,'validation':s,'test':intensity_metrics(ds.intensity[te],pred),'n_features':int(A.shape[1])},pred,m,te

def lexical_matrix(ds,rows_fit):
    from sklearn.feature_extraction.text import TfidfVectorizer
    if ds.language=='en':v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
    else:v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True)
    v.fit([ds.texts[i] for i in rows_fit])
    return v.transform(ds.texts)

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=lambda o:o.item() if hasattr(o,'item') else str(o)))
