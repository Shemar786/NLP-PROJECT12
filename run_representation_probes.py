"""Probe collected Gemma representations using frozen conversation splits.

Ranks features on training only; chooses regularization and count on validation.
No model download occurs. Requires a completed, real-weight collector manifest.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,json,csv,re
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from run_baselines import cm,rm,MASK

ROOT=Path(__file__).resolve().parent

def bh(p):
    p=np.asarray(p);order=np.argsort(p);q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    result=np.empty_like(q);result[order]=np.minimum(q,1);return result

def nuisance(rows,labels):
    return np.array([[1]+[int(r['emotion']==k) for k in labels[1:]]+[np.log1p(len(r['text'].split())),len(MASK.findall(r['text']))] for r in rows],dtype=float)

def residualized_associations(features,intensity,covariates,train,validation):
    # Training nuisance fit is applied unchanged to validation.
    beta_f=np.linalg.lstsq(covariates[train],features[train],rcond=None)[0]
    beta_y=np.linalg.lstsq(covariates[train],intensity[train],rcond=None)[0]
    f=features-covariates@beta_f;y=intensity-covariates@beta_y
    def correlations(indices):
        a=f[indices]-f[indices].mean(0);b=y[indices]-y[indices].mean()
        return np.divide(b@a,np.sqrt((a*a).sum(0)*(b*b).sum()),out=np.zeros(features.shape[1]),where=(a*a).sum(0)*(b*b).sum()>1e-16)
    r=correlations(train);vr=correlations(validation);df=max(1,len(train)-np.linalg.matrix_rank(covariates[train])-1)
    stat=np.abs(r)*np.sqrt(df/np.maximum(1-r*r,1e-15));p=2*student_t.sf(stat,df)
    return r,vr,bh(p)

def probe(X,Y,Z,train,validation,test,labels,ranked=None):
    counts=[X.shape[1]] if ranked is None else sorted(set(min(k,X.shape[1]) for k in [32,128,512]))
    category_best=None;intensity_best=None
    for count in counts:
        cols=np.arange(X.shape[1]) if ranked is None else ranked[:count]
        for C in [.1,1.,10.]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=C,class_weight='balanced',max_iter=2000,random_state=42))
            model.fit(X[train][:,cols],Y[train]);score=cm(Y[validation],model.predict(X[validation][:,cols]),labels)['macro_f1']
            if category_best is None or score>category_best[0]:category_best=(score,count,C,model,cols)
        for alpha in [.1,1.,10.,100.]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
            model.fit(X[train][:,cols],Z[train]);score=rm(Z[validation],np.clip(model.predict(X[validation][:,cols]),1,5))['mae']
            if intensity_best is None or score<intensity_best[0]:intensity_best=(score,count,alpha,model,cols)
    score,k,C,m,cols=category_best;category={'validation_macro_f1':score,'selected_count':k,'C':C,'test':cm(Y[test],m.predict(X[test][:,cols]),labels),'selected_columns':cols.tolist()}
    score,k,alpha,m,cols=intensity_best;intensity={'validation_mae':score,'selected_count':k,'alpha':alpha,'test':rm(Z[test],np.clip(m.predict(X[test][:,cols]),1,5)),'selected_columns':cols.tolist()}
    return {'category':category,'intensity':intensity}

def main(args):
    folder=ROOT/'results/gemma';manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['status']!='collected':raise ValueError('Collector is incomplete')
    rows={r['id']:r for r in json.loads((ROOT/'data/processed.json').read_text())}
    result={'status':'running probes','collector_model_revision':manifest['model_revision'],'collector_sae_revision':manifest['sae_revision'],'split_seed':manifest['seed'],'scope':'technical subset' if manifest['limit_per_category_per_split'] else 'full ESConv pilot','layers':{},'selection_protocol':'training rankings; validation settings; test evaluation once','limitations':['partial-correlation q values are exploratory and rely on linear nuisance and independence assumptions','topic confounds and category-preserving permutation controls remain required for feature interpretation','a probe does not establish a causal or interpretable emotion feature']}
    for layer in args.layers:
        with np.load(folder/f'layer_{layer}.npz') as archive:
            ids=archive['ids'];splits=archive['splits'];ordered=[rows[int(i)] for i in ids]
            Y=np.array([r['emotion'] for r in ordered]);Z=np.array([r['intensity'] for r in ordered],dtype=float);labels=sorted(set(Y));cov=nuisance(ordered,labels)
            indices=[np.where(splits==k)[0] for k in ['train','validation','test']];train,validation,test=indices
            if not all(len(v)>0 for v in indices):raise ValueError('Missing split')
            if len(train)<=np.linalg.matrix_rank(cov[train])+3:raise ValueError('Too few training examples for adjusted association analysis; expand collector --limit')
            if 'matched_lexical_baseline' not in result:
                v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
                a=v.fit_transform([ordered[i]['text'] for i in train]);b=v.transform([ordered[i]['text'] for i in validation]);c=v.transform([ordered[i]['text'] for i in test])
                candidates=[]
                for C in [.1,1.,10.]:
                    m=LogisticRegression(C=C,class_weight='balanced',max_iter=2000,random_state=42).fit(a,Y[train]);score=cm(Y[validation],m.predict(b),labels)['macro_f1'];candidates.append((score,C,m))
                score,C,m=max(candidates,key=lambda x:x[0]);category={'C':C,'validation_macro_f1':score,'test':cm(Y[test],m.predict(c),labels)}
                candidates=[]
                for alpha in [.1,1.,10.,100.]:
                    m=Ridge(alpha=alpha,solver='lsqr').fit(a,Z[train]);score=rm(Z[validation],np.clip(m.predict(b),1,5))['mae'];candidates.append((score,alpha,m))
                score,alpha,m=min(candidates,key=lambda x:x[0]);intensity={'alpha':alpha,'validation_mae':score,'test':rm(Z[test],np.clip(m.predict(c),1,5))}
                result['matched_lexical_baseline']={'category':category,'intensity':intensity,'ids':list(map(int,ids))}
            layer_result={'split_counts':{k:len(v) for k,v in zip(['train','validation','test'],indices)},'representations':{}}
            for name in ['residual_mean','residual_last','mean','max','frequency','last']:
                X=archive[name].astype(np.float64)
                if not np.isfinite(X).all():raise ValueError('Nonfinite representation')
                if name.startswith('residual'):
                    ranked=None
                else:
                    varying=np.var(X[train],axis=0)>1e-12
                    scores=np.full(X.shape[1],-np.inf)
                    scores[varying]=np.nan_to_num(f_classif(X[train][:,varying],Y[train])[0],nan=-np.inf)
                    ranked=np.argsort(-scores,kind='stable')
                    ranked=ranked[np.isfinite(scores[ranked])]
                    if not len(ranked):raise ValueError('No varying SAE features')
                    # Only informative columns enter the candidate list.
                    compact=X[:,ranked];fitted=probe(compact,Y,Z,*indices,labels,ranked=np.arange(len(ranked)))
                    for task in ['category','intensity']:
                        fitted[task]['selected_columns']=[int(ranked[j]) for j in fitted[task]['selected_columns']]
                    layer_result['representations'][name]=fitted
                    continue
                layer_result['representations'][name]=probe(X,Y,Z,*indices,labels,ranked=ranked)
            X=archive['mean'].astype(np.float64);r,vr,q=residualized_associations(X,Z,cov,train,validation)
            # Intensity gets its own training ranking, rather than category F scores.
            rank=np.argsort(-np.abs(r),kind='stable');rank=rank[np.var(X[train][:,rank],axis=0)>1e-12]
            intensity_fit=probe(X[:,rank],Y,Z,*indices,labels,ranked=np.arange(len(rank)))['intensity']
            intensity_fit['selected_columns']=[int(rank[j]) for j in intensity_fit['selected_columns']]
            layer_result['intensity_ranked_mean']=intensity_fit
            top=rank[:50]
            with open(folder/f'layer_{layer}_intensity_features.csv','w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['feature_id','train_adjusted_r','train_bh_q','validation_adjusted_r','same_sign']);w.writeheader()
                for j in top:w.writerow({'feature_id':int(j),'train_adjusted_r':float(r[j]),'train_bh_q':float(q[j]),'validation_adjusted_r':float(vr[j]),'same_sign':bool(r[j]*vr[j]>0)})
            layer_result['adjusted_intensity_features']={'train_q_below_05':int((q<.05).sum()),'top50_validation_sign_agreement':float(np.mean(r[top]*vr[top]>0)),'nuisance':'emotion category, log word count, fixed explicit-emotion-word count'}
            result['layers'][str(layer)]=layer_result
            (folder/'probe_results.json').write_text(json.dumps(result,indent=2))
            print('Completed layer',layer,flush=True)
    category_candidates=[(v['category']['validation_macro_f1'],layer,name) for layer,data in result['layers'].items() for name,v in data['representations'].items()]
    intensity_candidates=[(v['intensity']['validation_mae'],layer,name) for layer,data in result['layers'].items() for name,v in data['representations'].items()]
    intensity_candidates.extend((data['intensity_ranked_mean']['validation_mae'],layer,'intensity_ranked_mean') for layer,data in result['layers'].items())
    result['validation_selected_category']=max(category_candidates,key=lambda x:x[0])
    result['validation_selected_intensity']=min(intensity_candidates,key=lambda x:x[0])
    result['status']='completed probes'
    (folder/'probe_results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--layers',nargs='+',type=int,default=[5,12,19]);main(parser.parse_args())
