"""Read-only statistics and plotting helpers for stage2_analysis.ipynb."""
import numpy as np
import pandas as pd


def ci_pair(value):
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        return value[0], value[1]
    return np.nan, np.nan


def forest(ax, frame, value='estimate', low='ci_low', high='ci_high', label='label', null=None, title=''):
    frame = frame.reset_index(drop=True)
    if frame.empty:
        ax.text(.5, .5, 'Results pending', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return
    for i, row in frame.iterrows():
        estimate = row.get(value, np.nan)
        if not pd.notna(estimate):
            continue
        lo, hi = row.get(low, np.nan), row.get(high, np.nan)
        if pd.notna(lo) and pd.notna(hi):
            ax.hlines(i, lo, hi, color='C0', lw=2)
        ax.plot(estimate, i, 'o', color='C0')
    ax.set(yticks=np.arange(len(frame)), yticklabels=frame[label], title=title)
    ax.invert_yaxis()
    if null is not None:
        ax.axvline(null, ls='--', color='gray', lw=1)


def cluster_weights(groups, samples=1000, seed=42):
    groups = np.asarray(groups, dtype=str)
    levels, inverse = np.unique(groups, return_inverse=True)
    if not len(levels):
        raise ValueError('No conversations to resample')
    counts = np.random.default_rng(seed).multinomial(len(levels), np.full(len(levels), 1/len(levels)), size=samples)
    return counts[:, inverse]


def percentiles(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if len(finite) < 2:
        return [np.nan, np.nan]
    return np.percentile(finite, [2.5, 97.5]).tolist()


def paired_scalar_effect(left, right, metrics, samples=1000, seed=42):
    """Pair task IDs first; bootstrap their conversation clusters, not condition rows."""
    if left.id.duplicated().any() or right.id.duplicated().any():
        raise ValueError('One frozen response per condition/task required')
    if set(left.id) != set(right.id):
        raise ValueError('Incomplete paired ID sets')
    a = left.sort_values('id').reset_index(drop=True)
    b = right.set_index('id').loc[a.id].reset_index()
    groups = a.conversation_id if 'conversation_id' in a else a.id
    if 'conversation_id' in b and not np.array_equal(np.asarray(groups), b.conversation_id.to_numpy()):
        raise ValueError('Conversation IDs differ across conditions')
    weights = cluster_weights(groups, samples, seed)
    result = []
    for metric in metrics:
        difference = a[metric].to_numpy(float)-b[metric].to_numpy(float)
        if not np.isfinite(difference).all():
            continue
        boot = (weights @ difference)/weights.sum(1)
        lo, hi = percentiles(boot)
        result.append({'metric': metric, 'estimate': float(difference.mean()), 'ci_low': lo, 'ci_high': hi,
                       'n_tasks': len(a), 'n_conversations': len(set(groups))})
    return pd.DataFrame(result)


def _recognition_values(group, weights, labels, multilabel):
    gold_sets = [set(v if isinstance(v, (list,tuple)) else [v]) for v in group.emotion]
    pred_sets = [set(v if isinstance(v, (list,tuple)) else [v]) for v in group.category_prediction]
    allowed = set(labels)
    if any(not v <= allowed for v in gold_sets+pred_sets):
        raise ValueError('Unknown emotion label in recognition records')
    if not multilabel and any(len(v)!=1 for v in gold_sets+pred_sets):
        raise ValueError('Single-label dataset has a non-singleton prediction')
    gold = np.array([[float(label in v) for label in labels] for v in gold_sets])
    pred = np.array([[float(label in v) for label in labels] for v in pred_sets])
    tp, actual, predicted = weights @ (gold*pred), weights @ gold, weights @ pred
    denom = actual+predicted
    f1 = np.divide(2*tp, denom, out=np.zeros_like(tp), where=denom>0).mean(1)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual>0).mean(1)
    exact = np.all(gold==pred,axis=1).astype(float)
    result = {'macro_f1':f1, 'uar':recall, 'exact_match' if multilabel else 'accuracy':(weights@exact)/weights.sum(1)}
    if 'intensity' in group and 'intensity_prediction' in group:
        y = pd.to_numeric(group.intensity,errors='coerce').to_numpy(float)
        p = pd.to_numeric(group.intensity_prediction,errors='coerce').to_numpy(float)
        keep = np.isfinite(y)&np.isfinite(p)
        if keep.any():
            w = weights[:,keep]; total = w.sum(1)
            y,p=y[keep],p[keep]
            with np.errstate(divide='ignore',invalid='ignore'):
                my,mp=(w@y)/total,(w@p)/total
                vy=np.maximum((w@(y*y))/total-my*my,0)
                vp=np.maximum((w@(p*p))/total-mp*mp,0)
                cov=(w@(y*p))/total-my*mp
                result['intensity_mae']=(w@np.abs(y-p))/total
                result['intensity_pearson']=np.where(vy*vp>1e-15,cov/np.sqrt(vy*vp),np.nan)
                den=vy+vp+(my-mp)**2
                result['intensity_ccc']=np.where(den>1e-15,2*cov/den,np.nan)
    return result


def recognition_bootstrap(frame, labels, multilabel, samples=1000, seed=42):
    """Native multi-/single-label metrics with paired conversation bootstrap CIs."""
    if frame.empty:
        return pd.DataFrame()
    if frame.duplicated(['condition','id']).any():
        raise ValueError('Recognition has multiple settings per condition/task')
    base=frame[frame.condition=='none'].sort_values('id').reset_index(drop=True)
    if base.empty:
        raise ValueError('No unsteered recognition baseline')
    if base.emotion.map(lambda v: isinstance(v,(list,tuple))).any():
        gold = base.emotion.map(lambda v: tuple(sorted(v))).tolist()
    else:
        gold = base.emotion.tolist()
    groups=base.conversation_id if 'conversation_id' in base else base.id
    weights=cluster_weights(groups,samples,seed).astype(float)
    # Row zero is the observed full sample; remaining rows are bootstrap draws.
    weights=np.vstack([np.ones(len(base)),weights])
    before=_recognition_values(base,weights,labels,multilabel)
    results=[]
    for condition,group in frame.groupby('condition',sort=False):
        if set(group.id)!=set(base.id):
            raise ValueError('Incomplete recognition coverage for '+condition)
        group=group.set_index('id').loc[base.id].reset_index()
        actual=group.emotion.map(lambda v: tuple(sorted(v)) if isinstance(v,(list,tuple)) else v).tolist()
        if actual!=gold:
            raise ValueError('Gold emotion annotations differ across conditions')
        if 'conversation_id' in group and list(group.conversation_id)!=list(groups):
            raise ValueError('Recognition conversation groups differ')
        current=_recognition_values(group,weights,labels,multilabel)
        for metric,values in current.items():
            lo,hi=percentiles(values[1:]);dl,dh=percentiles(values[1:]-before[metric][1:])
            results.append({'condition':condition,'metric':metric,'estimate':float(values[0]),
                'ci_low':lo,'ci_high':hi,'delta':float(values[0]-before[metric][0]),
                'delta_ci_low':dl,'delta_ci_high':dh,'n_tasks':len(base),
                'n_conversations':len(set(groups)),'finite_bootstrap_draws':int(np.isfinite(values[1:]).sum())})
    return pd.DataFrame(results)
