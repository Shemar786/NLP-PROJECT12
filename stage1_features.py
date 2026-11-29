"""Stage 1c: identify category- and intensity-related SAE features at the selected layer.

Category: one-vs-rest AUROC (Mann-Whitney), Cohen's d, activation frequency, and a selectivity index
on training rows, BH-corrected per label, with validation AUROC as a held-out check.
Intensity: raw, nuisance-adjusted (category, length, explicit emotion words, topic), and within-emotion
correlations (pooled after demeaning within single-label categories, and per category), category-preserving
permutation p-values, cross-category sign consistency, and validation sign checks. Features are typed as
intensity-encoding, category-selective, both, or neither. Feature sets for Stage 2 steering (including a
shuffled-label control) and top-activating training contexts are written alongside.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import norm,t as student_t
from emotion_common import (aligned,load_manifest,load_features,stage1_dir,STAGE1,write_json,dense,active_columns,auroc_columns,
    nuisance,residualize,column_correlation,bh)

def mw_p(auc,n1,n0):
    z=(auc-.5)*n1*n0/np.sqrt(n1*n0*(n1+n0+1)/12)
    return 2*norm.sf(np.abs(z))

def corr_p(r,df):return 2*student_t.sf(np.abs(r)*np.sqrt(df/np.maximum(1-r*r,1e-12)),df)

def category_analysis(ds,A,V,train,validation,cols):
    """Per label statistics for active columns (A: train, V: validation, dense)."""
    out={};means={}
    for k,label in enumerate(ds.labels):
        pos=ds.Y[train,k]==1;vpos=ds.Y[validation,k]==1;n1,n0=pos.sum(),(~pos).sum()
        if n1<2 or n0<2:continue
        auc=auroc_columns(A,pos);p=mw_p(auc,n1,n0)
        sd=np.sqrt(((n1-1)*A[pos].var(0,ddof=1)+(n0-1)*A[~pos].var(0,ddof=1))/(n1+n0-2))
        out[label]={'auroc':auc,'p':p,'q':bh(p),'mean_pos':A[pos].mean(0),'mean_neg':A[~pos].mean(0),
            'cohen_d':np.divide(A[pos].mean(0)-A[~pos].mean(0),sd,out=np.zeros_like(sd),where=sd>1e-12),
            'freq_pos':(A[pos]>0).mean(0),'freq_neg':(A[~pos]>0).mean(0),
            'val_auroc':auroc_columns(V,vpos) if 0<vpos.sum()<len(vpos) else np.full(len(cols),np.nan)}
        means[label]=A[(ds.single[train]==label)].mean(0) if (ds.single[train]==label).any() else A[pos].mean(0)
    M=np.stack([means[l] for l in out])
    for j,label in enumerate(out):
        others=np.delete(M,j,0).mean(0);out[label]['selectivity']=np.divide(M[j]-others,M[j]+others,out=np.zeros(len(cols)),where=(M[j]+others)>1e-12)
    return out

def within_matrix(ds,A,z,rows):
    """Demean features and intensity within single-label categories."""
    f=A.copy();y=z.copy();strata=ds.single[rows]
    for label in set(strata):
        m=strata==label;f[m]-=f[m].mean(0);y[m]-=y[m].mean()
    return f,y

def permutation_p(f,y,strata,r,n_perm,seed,chunk=100):
    """Category-preserving permutation: intensity shuffled within each emotion category."""
    rng=np.random.default_rng(seed);fn=f/np.maximum(np.linalg.norm(f,axis=0),1e-12);exceed=np.zeros(f.shape[1])
    groups=[np.where(strata==s)[0] for s in set(strata)]
    for start in range(0,n_perm,chunk):
        P=np.empty((len(y),min(chunk,n_perm-start)))
        for c in range(P.shape[1]):
            yp=y.copy()
            for g in groups:yp[g]=y[rng.permutation(g)]
            P[:,c]=yp
        P/=np.maximum(np.linalg.norm(P,axis=0),1e-12)
        exceed+=(np.abs(fn.T@P)>=np.abs(r)[:,None]-1e-12).sum(1)
    return (exceed+1)/(n_perm+1)

def intensity_analysis(ds,X,train,validation,cols,args):
    tr=train[np.isfinite(ds.intensity[train])];va=validation[np.isfinite(ds.intensity[validation])]
    both=np.concatenate([tr,va]);cov=nuisance(ds,both,topic=True);fit=np.arange(len(tr))
    F=dense(X[both],cols);z=ds.intensity[both]
    res={'raw_r':column_correlation(F[fit],z[fit])}
    fr=residualize(F,cov,fit);zr=residualize(z,cov,fit)
    res['adjusted_r']=column_correlation(fr[fit],zr[fit]);res['val_adjusted_r']=column_correlation(fr[len(tr):],zr[len(tr):])
    df=max(len(tr)-np.linalg.matrix_rank(cov[fit])-1,1);res['adjusted_q']=bh(corr_p(res['adjusted_r'],df))
    single_tr=tr[ds.single[tr]!='']
    A=dense(X[single_tr],cols);f,y=within_matrix(ds,A,ds.intensity[single_tr],single_tr)
    res['within_r']=column_correlation(f,y);res['within_q']=bh(corr_p(res['within_r'],max(len(single_tr)-len(set(ds.single[single_tr]))-1,1)))
    res['perm_p']=permutation_p(f,y,ds.single[single_tr],res['within_r'],args.permutations,args.seed) if args.permutations else np.full(len(cols),np.nan)
    single_va=va[ds.single[va]!=''];fv,yv=within_matrix(ds,dense(X[single_va],cols),ds.intensity[single_va],single_va)
    res['val_within_r']=column_correlation(fv,yv)
    per={}
    for label in sorted(set(ds.single[single_tr])):
        m=ds.single[single_tr]==label;zz=ds.intensity[single_tr][m]
        if m.sum()>=10 and np.std(zz)>0:per[label]=column_correlation(A[m],zz)
    res['per_category_r']=per
    if per:
        signs=np.sign(np.stack(list(per.values())));res['sign_consistency']=np.mean(signs==np.sign(res['within_r'])[None],axis=0)
    else:res['sign_consistency']=np.full(len(cols),np.nan)
    return res

def top_sets(scores,eligible,k):
    order=np.argsort(-scores,kind='stable');strict=[j for j in order if eligible[j]][:k]
    return strict if len(strict)==k else strict+[j for j in order if j not in strict][:k-len(strict)],len(strict)<k

def main(args):
    manifest=load_manifest(args.dataset);selection=json.loads((STAGE1/'layer_selection.json').read_text()) if (STAGE1/'layer_selection.json').exists() else {}
    sel=selection.get('datasets',{}).get(args.dataset,{})
    layer=args.layer if args.layer is not None else sel.get('selected_layer')
    pooling=args.pooling or sel.get('selected_pooling','sae_mean')
    if layer is None:raise ValueError('No selected layer; run scripts/stage1_select_layers.sh or pass --layer')
    ds=aligned(args.dataset,manifest);X=load_features(args.dataset,layer,pooling);train,validation,_=ds.split_indices()
    cols=active_columns(X,train,args.min_frequency);A=dense(X[train],cols);V=dense(X[validation],cols)
    name = f'features_layer{layer}'
    if pooling == 'sae_frequency':
        name += '_frequency'
    out = args.output or stage1_dir(args.dataset) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f'{args.dataset} layer {layer} {pooling}: {len(cols)} active features',flush=True)
    cat=category_analysis(ds,A,V,train,validation,cols);inten=intensity_analysis(ds,X,train,validation,cols,args)
    labels=list(cat)
    max_dev=np.nanmax(np.stack([np.abs(cat[l]['auroc']-.5) for l in labels]),0)
    cat_sig=np.stack([(cat[l]['q']<.05)&(cat[l]['auroc']>=args.min_auroc)&(np.nan_to_num(cat[l]['val_auroc'])>=args.min_val_auroc) for l in labels]).any(0)
    int_sig=(inten['within_q']<.05)&(np.nan_to_num(inten['perm_p'],nan=0)<.05)&(np.sign(inten['within_r'])==np.sign(inten['val_within_r']))&(np.nan_to_num(inten['sign_consistency'],nan=1)>=args.min_sign_consistency)
    kind=np.where(int_sig&(max_dev<args.max_category_deviation),'intensity',np.where(int_sig&cat_sig,'both',np.where(cat_sig,'category','none')))
    # Wide CSVs for the notebook.
    with open(out/'category_features.csv','w',newline='') as fh:
        w=csv.writer(fh);w.writerow(['feature_id','label','auroc','q','cohen_d','mean_pos','mean_neg','freq_pos','freq_neg','selectivity','val_auroc','type'])
        for l in labels:
            for j in np.argsort(-cat[l]['auroc'])[:args.csv_top]:
                c=cat[l];w.writerow([int(cols[j]),l]+[float(c[k][j]) for k in ['auroc','q','cohen_d','mean_pos','mean_neg','freq_pos','freq_neg','selectivity','val_auroc']]+[kind[j]])
    per_labels=list(inten['per_category_r'])
    with open(out/'intensity_features.csv','w',newline='') as fh:
        w=csv.writer(fh);w.writerow(['feature_id','raw_r','adjusted_r','adjusted_q','within_r','within_q','perm_p','val_within_r','val_adjusted_r','sign_consistency','max_category_auroc_dev','type']+[f'r_{l}' for l in per_labels])
        for j in np.argsort(-np.abs(inten['within_r']))[:args.csv_top]:
            w.writerow([int(cols[j])]+[float(inten[k][j]) for k in ['raw_r','adjusted_r','adjusted_q','within_r','within_q','perm_p','val_within_r','val_adjusted_r','sign_consistency']]+[float(max_dev[j]),kind[j]]+[float(inten['per_category_r'][l][j]) for l in per_labels])
    # Steering sets: category features amplify their emotion; intensity sets split by correlation sign.
    sets={'layer':int(layer),'pooling':pooling,'k':args.k,'category':{},'category_relaxed':{},'shuffled_category':{}}
    for l in labels:
        c=cat[l];ok=(c['q']<.05)&(c['auroc']>=args.min_auroc)&(np.nan_to_num(c['val_auroc'])>=args.min_val_auroc)&(c['cohen_d']>0)
        chosen,relaxed=top_sets(c['auroc'],ok,args.k);sets['category'][l]=[int(cols[j]) for j in chosen];sets['category_relaxed'][l]=relaxed
    r=inten['within_r']
    for name,sign in [('intensity_pos',1),('intensity_neg',-1)]:
        chosen,relaxed=top_sets(sign*r,int_sig&(np.sign(r)==sign),args.k);sets[name]=[int(cols[j]) for j in chosen];sets[name+'_relaxed']=relaxed
    # Shuffled-label control: identical selection after permuting training labels.
    rng=np.random.default_rng(args.seed);perm=rng.permutation(len(train))
    for k,l in enumerate(ds.labels):
        if l not in cat:continue
        auc=auroc_columns(A,ds.Y[train,k][perm]==1);sets['shuffled_category'][l]=[int(cols[j]) for j in np.argsort(-auc)[:args.k]]
    write_json(out/'feature_sets.json',sets)
    # Top-activating training contexts for every steering feature (inspect before naming features).
    examples={}
    for f in sorted({j for v in [*sets['category'].values(),sets['intensity_pos'],sets['intensity_neg']] for j in v}):
        act=dense(X[train],[f]).ravel();top=np.argsort(-act)[:args.examples]
        examples[str(f)]=[{'id':str(ds.ids[train[i]]),'activation':float(act[i]),'labels':[l for k,l in enumerate(ds.labels) if ds.Y[train[i],k]],'intensity':float(ds.intensity[train[i]]),'text':ds.texts[train[i]][:400]} for i in top if act[i]>0]
    write_json(out/'feature_examples.json',examples)
    summary={'dataset':args.dataset,'layer':int(layer),'pooling':pooling,'active_features':int(len(cols)),'type_counts':{t:int((kind==t).sum()) for t in ['intensity','category','both','none']},
        'category_significant_per_label':{l:int(((cat[l]['q']<.05)&(cat[l]['auroc']>=args.min_auroc)).sum()) for l in labels},
        'intensity_within_q_below_05':int((inten['within_q']<.05).sum()),'intensity_perm_p_below_05':int((np.nan_to_num(inten['perm_p'],nan=1)<.05).sum()),
        'intensity_adjusted_q_below_05':int((inten['adjusted_q']<.05).sum()),
        'thresholds':{k:getattr(args,k) for k in ['min_auroc','min_val_auroc','min_sign_consistency','max_category_deviation','min_frequency','permutations']},
        'note':'Feature names require inspection of feature_examples.json; associations are not causal evidence.'}
    write_json(out/'summary.json',summary);print(json.dumps(summary['type_counts']),'->',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['esconv','emotwics'],required=True)
    p.add_argument('--layer',type=int,help='default: selected layer in results/stage1/layer_selection.json')
    p.add_argument('--output', type=Path, help='Override the feature discovery output directory')
    p.add_argument('--pooling',choices=['sae_mean','sae_max','sae_frequency','sae_last'])
    p.add_argument('--k',type=int,default=8,help='features per steering set')
    p.add_argument('--permutations',type=int,default=1000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-frequency',type=float,default=.01,help='minimum training activation frequency of analysed features')
    p.add_argument('--min-auroc',type=float,default=.6);p.add_argument('--min-val-auroc',type=float,default=.55)
    p.add_argument('--min-sign-consistency',type=float,default=.6);p.add_argument('--max-category-deviation',type=float,default=.15)
    p.add_argument('--csv-top',type=int,default=300);p.add_argument('--examples',type=int,default=8)
    main(p.parse_args())
