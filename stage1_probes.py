"""Stage 1d: test-set emotion recognition and intensity estimation from Gemma representations.

For each layer and representation (residual mean/last, SAE mean/max/frequency/last with training-ranked
top-k features, SAE features ranked by adjusted intensity association) the feature count and regularization
are chosen on validation and the test split is evaluated once. A matched lexical TF-IDF baseline uses the
same examples. Category: Macro-F1 and UAR; intensity: CCC and Pearson (plus Spearman, MAE).
ESConv repeats over split seeds 42-46 when every example was extracted; bootstrap CIs use the primary seed.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from emotion_common import (aligned,load_manifest,load_features,stage1_dir,STAGE1,write_json,category_ranking,intensity_ranking,
    fit_category,fit_intensity,lexical_matrix,category_metrics,intensity_metrics,bootstrap_ci)

REPRESENTATIONS=['residual_mean','residual_last','sae_mean','sae_max','sae_frequency','sae_last']

def best_over_k(fit,ds,X,idx,scores,ks,key,higher):
    best=None
    for k in ks:
        cols=np.argsort(-scores,kind='stable')[:k];cols=cols[np.isfinite(scores[cols])]
        res=fit(ds,X,idx,cols);score=res[0]['validation'][key]
        if best is None or (score>best[2] if higher else score<best[2]):best=(res,len(cols),score)
    res,k,_=best;res[0]['k']=int(k);return res

def evaluate(ds,X,idx,name,ks):
    tr=idx[0]
    if name.startswith('residual') or name=='lexical':
        cat=fit_category(ds,X,idx,None);inten=fit_intensity(ds,X,idx,None)
    else:
        cat=best_over_k(fit_category,ds,X,idx,category_ranking(ds,X,tr),ks,'macro_f1',True)
        inten=best_over_k(fit_intensity,ds,X,idx,intensity_ranking(ds,X,tr),ks,'mae',False)
    return cat,inten

def intervals(ds,idx,cat_pred,inten,samples):
    te=idx[2];groups=ds.groups[te]
    def cat_stat(metric):
        return lambda s:category_metrics(ds,te[s],cat_pred[s])[metric]
    _,pred,_,rows=inten;g2=ds.groups[rows]
    return {'macro_f1':bootstrap_ci(cat_stat('macro_f1'),len(te),groups,samples),'uar':bootstrap_ci(cat_stat('uar'),len(te),groups,samples),
            'ccc':bootstrap_ci(lambda s:intensity_metrics(ds.intensity[rows][s],pred[s])['ccc'],len(rows),g2,samples),
            'pearson':bootstrap_ci(lambda s:intensity_metrics(ds.intensity[rows][s],pred[s])['pearson'],len(rows),g2,samples)}

def run_layer(dataset,manifest,seed,layer,ks,bootstrap,primary,selected):
    """All representations at one layer (layer None = lexical baseline) for one split seed."""
    ds=aligned(dataset,manifest,seed);idx=ds.split_indices();runs=[];rows_out=[];preds={}
    reps=[('lexical',lexical_matrix(ds,idx[0]))] if layer is None else [(name,None) for name in REPRESENTATIONS]
    for name,X in reps:
        X=X if X is not None else load_features(dataset,layer,name)
        cat,inten=evaluate(ds,X,idx,name,ks)
        run={'seed':seed,'layer':layer,'representation':name,'category':cat[0],'intensity':inten[0]}
        if seed==primary and bootstrap and (layer is None or layer==selected):run['test_ci95']=intervals(ds,idx,cat[1],inten,bootstrap)
        if seed==primary and layer in (None,selected):preds[(name,layer)]=(cat[1],inten[1],inten[3])
        runs.append(run)
        for task,r in [('category',cat[0]),('intensity',inten[0])]:
            rows_out.append({'dataset':dataset,'seed':seed,'layer':'' if layer is None else layer,'representation':name,'task':task,'k':r.get('k',r['n_features']),
                **{f'val_{m}':v for m,v in r['validation'].items()},**{f'test_{m}':v for m,v in r['test'].items()}})
        print(dataset,seed,layer,name,'F1',round(cat[0]['test']['macro_f1'],3),'CCC',inten[0]['test']['ccc'],flush=True)
    return runs,rows_out,preds

def main(args):
    for dataset in args.datasets:
        manifest=load_manifest(dataset);layers=sorted(int(l) for l in manifest['layers'])
        seeds=args.esconv_seeds if dataset=='esconv' and manifest['limit_per_stratum_per_split']==0 else [manifest['split_seed']]
        primary=manifest['split_seed'];selection=json.loads((STAGE1/'layer_selection.json').read_text()).get('datasets',{}).get(dataset,{}) if (STAGE1/'layer_selection.json').exists() else {}
        rows_out=[];result={'dataset':dataset,'seeds':seeds,'selected_layer':selection.get('selected_layer'),'runs':[]};preds={}
        # (seed, layer) jobs are independent; results are gathered in a fixed order.
        jobs=[(dataset,manifest,seed,layer,args.ks,args.bootstrap,primary,selection.get('selected_layer')) for seed in seeds for layer in [None]+layers]
        with ProcessPoolExecutor(min(args.jobs,len(jobs))) as pool:
            for runs,rows,pr in pool.map(run_layer,*zip(*jobs)):
                result['runs']+=runs;rows_out+=rows;preds.update(pr)
        out=stage1_dir(dataset);write_json(out/'probe_results.json',result)
        keys=sorted({k for r in rows_out for k in r},key=lambda k:list(rows_out[0]).index(k) if k in rows_out[0] else 99)
        with open(out/'probe_table.csv','w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=keys);w.writeheader();w.writerows(rows_out)
        # Test predictions on the primary seed for the selected layer (notebook confusion matrices).
        ds=aligned(dataset,manifest,primary);te=ds.split_indices()[2]
        with open(out/'test_predictions.csv','w',newline='') as fh:
            w=csv.writer(fh);w.writerow(['representation','layer','id','gold_labels','pred_labels','gold_intensity','pred_intensity'])
            for (name,layer),(cp,ip,irows) in preds.items():
                if layer not in (None,selection.get('selected_layer')):continue
                ipos=dict(zip(irows,ip))
                for i,p in zip(te,cp):
                    gold='|'.join(l for k,l in enumerate(ds.labels) if ds.Y[i,k]);pred='|'.join(l for k,l in enumerate(ds.labels) if p[k]) if ds.multilabel else p
                    w.writerow([name,'' if layer is None else layer,ds.ids[i],gold,pred,ds.intensity[i],ipos.get(i,'')])
        print('Saved',out/'probe_results.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['esconv','emotwics'],choices=['esconv','emotwics'])
    p.add_argument('--esconv-seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--ks',nargs='+',type=int,default=[32,128,512])
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--jobs',type=int,default=int(os.environ.get('JOBS',6)),help='(seed, layer) jobs in parallel (each uses OMP_NUM_THREADS threads)')
    main(p.parse_args())
