"""CPU-only paired bootstrap helpers for the read-only steering notebook."""
import numpy as np
import pandas as pd


def collapse_random_table(table):
    """One descriptive random-seed mean per alpha for validation curves."""
    if table.empty:
        return table.copy()
    mask = table.condition.str.startswith('random_')
    random = table[mask]
    if random.empty:
        return table.copy()
    numeric = [c for c in random.select_dtypes(include='number') if c != 'alpha']
    average = random.groupby('alpha')[numeric].mean().reset_index()
    average['condition'] = 'random_mean'
    return pd.concat([table[~mask], average], ignore_index=True)


def _metrics_from_confusion(confusion):
    # Last two dimensions are gold/predicted labels; zero-support labels score zero.
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    actual, predicted = confusion.sum(-1), confusion.sum(-2)
    recall = np.divide(tp, actual, out=np.zeros_like(tp, dtype=float), where=actual > 0)
    denom = actual + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return {'macro_f1': f1.mean(-1), 'uar': recall.mean(-1)}


def recognition_intervals(records, samples=2000, seed=42):
    """Single-label recognition; average seed-level metrics, paired ID resampling.

    The same resampled conversations are used for every condition and random seed.
    Random mean is mean(metric per seed), never a majority-vote classifier.
    """
    if records.empty:
        return pd.DataFrame()
    if records.emotion.map(lambda x: isinstance(x, (list, tuple))).any():
        raise ValueError('This legacy notebook helper expects single-label recognition, not multilabel records.')
    if records.duplicated(['condition', 'id']).any():
        raise ValueError('Recognition needs one frozen setting per condition and conversation')
    base = records[records.condition == 'none'].sort_values('id')
    if base.empty:
        raise ValueError('Missing none baseline')
    ids = base.id.tolist()
    if len(ids) < 2:
        raise ValueError('At least two conversations are needed for bootstrap intervals')
    labels = sorted(records.emotion.unique())
    index = {label: i for i, label in enumerate(labels)}
    gold = base.emotion.map(index).to_numpy()
    count, width = len(ids), len(labels)
    rng = np.random.default_rng(seed)
    # Paired resampling weights, shared across all treatment/seed computations.
    weights = rng.multinomial(count, np.full(count, 1 / count), size=samples)
    draws, points = {}, {}
    for condition, group in records.groupby('condition', sort=True):
        if set(group.id) != set(ids):
            raise ValueError(f'Incomplete paired recognition: {condition}')
        group = group.set_index('id').loc[ids]
        if not np.array_equal(group.emotion.map(index).to_numpy(), gold):
            raise ValueError('Gold emotion mismatch across conditions')
        pred = group.category_prediction.map(index)
        if pred.isna().any():
            raise ValueError('Unknown predicted emotion')
        cell = gold * width + pred.to_numpy(dtype=int)
        indicators = np.eye(width * width)[cell]
        boot = (weights @ indicators).reshape(samples, width, width)
        actual = indicators.sum(0).reshape(width, width)
        draws[condition] = _metrics_from_confusion(boot)
        points[condition] = _metrics_from_confusion(actual)
    random = [c for c in points if c.startswith('random_')]
    if random:
        points['random_mean'] = {m: float(np.mean([points[c][m] for c in random])) for m in ['macro_f1', 'uar']}
        draws['random_mean'] = {m: np.mean([draws[c][m] for c in random], axis=0) for m in ['macro_f1', 'uar']}
    rows = []
    for condition in points:
        if condition.startswith('random_') and condition != 'random_mean':
            continue
        for metric in ['macro_f1', 'uar']:
            absolute = draws[condition][metric]
            delta = absolute - draws['none'][metric]
            low, high = np.percentile(absolute, [2.5, 97.5])
            dl, dh = np.percentile(delta, [2.5, 97.5])
            rows.append({'condition': condition, 'metric': metric, 'n': count,
                'estimate': float(points[condition][metric]), 'ci_low': low, 'ci_high': high,
                'difference': float(points[condition][metric] - points['none'][metric]),
                'delta_ci_low': dl, 'delta_ci_high': dh, 'n_random_seeds': len(random) if condition == 'random_mean' else 1})
    return pd.DataFrame(rows)


def mean_intervals(records, metrics, samples=2000, seed=42):
    """Pointwise response metrics; random seeds averaged within each conversation."""
    if records.empty:
        return pd.DataFrame()
    if records.duplicated(['condition', 'id']).any():
        raise ValueError('Expected one frozen setting per condition/conversation')
    data = records.copy()
    random = data[data.condition.str.startswith('random_')]
    if not random.empty:
        counts = random.groupby('id').condition.nunique()
        if counts.nunique() != 1 or counts.iloc[0] != random.condition.nunique():
            raise ValueError('Incomplete random seed coverage')
        average = random.groupby('id')[metrics].mean().reset_index()
        average['condition'] = 'random_mean'
        data = pd.concat([data[~data.condition.str.startswith('random_')], average], ignore_index=True)
    base = data[data.condition == 'none'].set_index('id').sort_index()
    ids = base.index.tolist()
    if len(ids) < 2:
        raise ValueError('At least two conversations are needed')
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=samples) / len(ids)
    rows = []
    for condition, group in data.groupby('condition', sort=True):
        if set(group.id) != set(ids):
            raise ValueError(f'Incomplete paired response metrics: {condition}')
        group = group.set_index('id').loc[ids]
        for metric in metrics:
            values, before = group[metric].to_numpy(float), base.loc[ids, metric].to_numpy(float)
            if not np.isfinite(values).all() or not np.isfinite(before).all():
                continue
            absolute, delta = weights @ values, weights @ (values - before)
            lo, hi = np.percentile(absolute, [2.5, 97.5])
            dl, dh = np.percentile(delta, [2.5, 97.5])
            rows.append({'condition': condition, 'metric': metric, 'n': len(ids),
                'estimate': values.mean(), 'ci_low': lo, 'ci_high': hi,
                'difference': (values - before).mean(), 'delta_ci_low': dl, 'delta_ci_high': dh})
    return pd.DataFrame(rows)


def interval_plot(ax, rows, delta=False, title=None):
    """Draw intervals explicitly; percentile intervals need not bracket point estimates."""
    rows = rows.reset_index(drop=True)
    estimate = 'difference' if delta else 'estimate'
    low, high = ('delta_ci_low', 'delta_ci_high') if delta else ('ci_low', 'ci_high')
    ax.hlines(np.arange(len(rows)), rows[low], rows[high], color='C0', linewidth=2)
    ax.plot(rows[estimate], np.arange(len(rows)), 'o', color='C0')
    ax.set(yticks=np.arange(len(rows)), yticklabels=rows.condition,
           xlabel='Difference vs none (95% paired bootstrap CI)' if delta else 'Estimate (95% bootstrap CI)', title=title)
    ax.invert_yaxis()
    if delta:
        ax.axvline(0, color='gray', linewidth=1, linestyle='--')
