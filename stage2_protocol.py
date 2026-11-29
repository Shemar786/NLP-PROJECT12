"""Shared, CPU-only safeguards and paired inference for the final experiments."""
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_config(path, config, outputs=()):
    """Resume only an identical protocol; legacy output without provenance is unsafe."""
    path = Path(path)
    config = json.loads(json.dumps(config))
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f'Protocol changed: {path}. Use a NEW EMOTION_STAGE2_ROOT; existing data are preserved.')
    else:
        if any(Path(p).exists() for p in outputs):
            raise ValueError(f'Unversioned output beside {path}; use a NEW EMOTION_STAGE2_ROOT.')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2, sort_keys=True))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def unique(rows, fields=('condition', 'alpha', 'id')):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise ValueError(f'Duplicate record: {key}')
        result[key] = row
    return result


def paired_mean(d, samples=5000, seed=42):
    """Conversation bootstrap CI and a separate paired sign-randomization test."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {'n': len(d), 'difference': float(d.mean()) if len(d) else None, 'ci95': None, 'p_permutation': None}
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(samples)])
    observed = abs(d.mean())
    null = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(samples)])
    return {'n': len(d), 'difference': float(d.mean()),
            'ci95': np.percentile(boot, [2.5, 97.5]).tolist(),
            'p_permutation': float((1 + np.sum(np.abs(null) >= observed - 1e-12)) / (samples + 1))}
