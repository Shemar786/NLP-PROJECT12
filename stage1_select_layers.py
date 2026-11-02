"""Stage 1b: compare candidate layers and select the layer(s) for feature analysis and steering.

For each dataset, layer, and SAE pooling (mean activation magnitude, max magnitude, nonzero frequency),
on training rows: one-vs-rest AUROC separation of emotion categories, within-category correlation with
intensity, and per-category activation profiles. Validation-only probes (top-k training-ranked features)
and ESConv split-seed stability complete the comparison. Layers whose SAE fraction of variance unexplained
exceeds --max-fvu are excluded. No test examples are used.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student_t
from emotion_common import (aligned,load_manifest,load_features,stage1_dir,STAGE1,write_json,dense,active_columns,auroc_columns,
    category_ranking,intensity_ranking,fit_category,fit_intensity,column_correlation,bh)

POOLINGS=['sae_mean','sae_max','sae_frequency']

def within_category(ds,X,rows):
    """Correlation with intensity after demeaning features and intensity within single-label categories."""
    rows=rows[(ds.single[rows]!='')&np.isfinite(ds.intensity[rows])];cols=active_columns(X,rows)
    f=dense(X[rows],cols);z=ds.intensity[rows].copy()
    for label in set(ds.single[rows]):
        m=ds.single[rows]==label;f[m]-=f[m].mean(0);z[m]-=z[m].mean()
    r=np.zeros(X.shape[1]);r[cols]=column_correlation(f,z);return r,len(rows)

def separation(ds,X,train,validation,top=50):
    cols=active_columns(X,train);A=dense(X[train],cols);V=dense(X[validation],cols);res={}
    targets=[ds.Y[:,k].astype(bool) for k in range(len(ds.labels))]
    aucs=np.stack([auroc_columns(A,t[train]) for t in targets]);val=[]
    for k,t in enumerate(targets):
        best=np.argsort(-np.nan_to_num(aucs[k],nan=0))[:20]
        if 0<t[validation].sum()<len(validation):val.append(np.nanmean(auroc_columns(V[:,best],t[validation])))
    top_auc=np.sort(np.nan_to_num(aucs,nan=.5),axis=1)[:,-top:]
    res['category']={'active_features':int(len(cols)),'selective_auroc_ge_0.7':int((np.nanmax(aucs,0)>=.7).sum()),
        'top50_mean_auroc':float(top_auc.mean()),'validation_auroc_of_train_top20':float(np.mean(val))}
    r,n=within_category(ds,X,train);vr,_=within_category(ds,X,validation)
    df=max(n-len(ds.labels)-2,1);p=2*student_t.sf(np.abs(r)*np.sqrt(df/np.maximum(1-r*r,1e-12)),df)
    best=np.argsort(-np.abs(r))[:top]
    res['intensity']={'top50_mean_abs_within_r':float(np.abs(r[best]).mean()),'train_bh_q_below_05':int((bh(p)<.05).sum()),
        'top50_validation_sign_agreement':float(np.mean(np.sign(r[best])==np.sign(vr[best])))}
    # Category profiles of activation magnitude/frequency over the 50 most category-selective features.
    sel=np.argsort(-np.nanmax(aucs,0))[:top]
    res['profile']={lab:float(A[ds.Y[train,k]==1][:,sel].mean()) if (ds.Y[train,k]==1).any() else None for k,lab in enumerate(ds.labels)}
    res['intensity_profile']={str(int(v)):float(A[ds.intensity[train]==v][:,sel].mean()) for v in sorted(set(ds.intensity[train][np.isfinite(ds.intensity[train])]))}
    return res,set(cols[np.argsort(-np.nanmax(aucs,0))[:top]].tolist())

def validation_probes(ds,X,idx,ks=(32,128,512)):
    tr=idx[0];cat=category_ranking(ds,X,tr);inten=intensity_ranking(ds,X,tr);out={}
    best=None
    for k in ks:
        cols=np.argsort(-cat,kind='stable')[:k];cols=cols[np.isfinite(cat[cols])]
        r,_,_=fit_category(ds,X,idx,cols)
        if best is None or r['validation']['macro_f1']>best['validation']['macro_f1']:best={**r,'k':int(len(cols))}
    out['category']={'k':best['k'],'C':best['C'],'validation':best['validation']}
    best=None
    for k in ks:
        cols=np.argsort(-inten,kind='stable')[:k];cols=cols[np.isfinite(inten[cols])]
        r,_,_,_=fit_intensity(ds,X,idx,cols)
        if best is None or r['validation']['mae']<best['validation']['mae']:best={**r,'k':int(len(cols))}
    out['intensity']={'k':best['k'],'alpha':best['alpha'],'validation':best['validation']}
    return out

def zscore(values):
    v=np.array(values,float);s=np.nanstd(v)
    return np.zeros_like(v) if not s else (v-np.nanmean(v))/s

def layer_entry(dataset,manifest,layer,seeds):
    """Separation, validation probes, and seed stability for every pooling at one layer."""
    info=manifest['layers'][str(layer)];entry={'mean_fvu':info['mean_fvu'],'mean_l0':info['mean_l0'],'sae':info['sae']['folder'],'poolings':{}}
    for pooling in POOLINGS:
        X=load_features(dataset,layer,pooling);per_seed=[];tops=[]
        for seed in seeds:
            ds=aligned(dataset,manifest,seed)
            idx=ds.split_indices();sep,top=separation(ds,X,idx[0],idx[1]);probes=validation_probes(ds,X,idx)
            per_seed.append({'seed':seed,'separation':sep,'probes':probes});tops.append(top)
        jac=[len(a&b)/len(a|b) for i,a in enumerate(tops) for b in tops[i+1:]]
        entry['poolings'][pooling]={'per_seed':per_seed,'val_category_macro_f1':float(np.mean([s['probes']['category']['validation']['macro_f1'] for s in per_seed])),
            'val_category_macro_f1_sd':float(np.std([s['probes']['category']['validation']['macro_f1'] for s in per_seed])),
            'val_category_uar':float(np.mean([s['probes']['category']['validation']['uar'] for s in per_seed])),
            'val_intensity_ccc':float(np.mean([s['probes']['intensity']['validation']['ccc'] or 0 for s in per_seed])),
            'val_intensity_pearson':float(np.mean([s['probes']['intensity']['validation']['pearson'] or 0 for s in per_seed])),
            'category_top50_auroc':float(np.mean([s['separation']['category']['top50_mean_auroc'] for s in per_seed])),
            'intensity_top50_within_r':float(np.mean([s['separation']['intensity']['top50_mean_abs_within_r'] for s in per_seed])),
            'top50_feature_jaccard_across_seeds':float(np.mean(jac)) if jac else None}
        print(dataset,'layer',layer,pooling,{k:round(v,3) for k,v in entry['poolings'][pooling].items() if isinstance(v,float)},flush=True)
    return entry

def main(args):
    report={'max_fvu':args.max_fvu,'datasets':{}}
    for dataset in args.datasets:
        manifest=load_manifest(dataset);layers=sorted(int(l) for l in manifest['layers'])
        seeds=args.esconv_seeds if dataset=='esconv' and manifest['limit_per_stratum_per_split']==0 else [manifest['split_seed']]
        # Layers are independent; each worker keeps the OMP_NUM_THREADS cap.
        with ProcessPoolExecutor(min(args.jobs,len(layers))) as pool:
            entries=pool.map(layer_entry,*zip(*[(dataset,manifest,l,seeds) for l in layers]))
            table={str(l):e for l,e in zip(layers,entries)}
        # Score = mean z-score over layers of validation probes and training separation (best pooling each).
        eligible=[l for l in table if table[l]['mean_fvu']<=args.max_fvu] or list(table)
        crit=['val_category_macro_f1','val_intensity_ccc','category_top50_auroc','intensity_top50_within_r']
        best_pool={c:{l:max(POOLINGS,key=lambda p:table[l]['poolings'][p][c]) for l in eligible} for c in crit}
        z={c:dict(zip(eligible,zscore([table[l]['poolings'][best_pool[c][l]][c] for l in eligible]))) for c in crit}
        for l in table:table[l]['score']=float(np.mean([z[c][l] for c in crit])) if l in eligible else None
        selected=max(eligible,key=lambda l:table[l]['score'])
        pooling=max(POOLINGS,key=lambda p:table[selected]['poolings'][p]['val_category_macro_f1']+(table[selected]['poolings'][p]['val_intensity_ccc'] or 0))
        report['datasets'][dataset]={'seeds':seeds,'layers':table,'eligible':eligible,'selected_layer':int(selected),'selected_pooling':pooling,'criteria':crit}
    if len(report['datasets'])>1:
        common=set.intersection(*[set(d['eligible']) for d in report['datasets'].values()])
        if common:report['joint_layer']=int(max(common,key=lambda l:np.mean([d['layers'][l]['score'] for d in report['datasets'].values()])))
    if 'esconv' in report['datasets']:report['steering_layer']=report['datasets']['esconv']['selected_layer']
    old=json.loads((STAGE1/'layer_selection.json').read_text()) if (STAGE1/'layer_selection.json').exists() else {}
    old.setdefault('datasets',{}).update(report['datasets']);report['datasets']=old['datasets']
    write_json(STAGE1/'layer_selection.json',{**old,**report})
    for d,v in report['datasets'].items():print(d,'selected layer',v['selected_layer'],'pooling',v['selected_pooling'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['esconv','emotwics'],choices=['esconv','emotwics'])
    p.add_argument('--esconv-seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--jobs',type=int,default=int(os.environ.get('JOBS',6)),help='layers processed in parallel (each uses OMP_NUM_THREADS threads)')
    p.add_argument('--max-fvu',type=float,default=.5,help='exclude layers whose SAE explains less than half the residual variance')
    main(p.parse_args())
