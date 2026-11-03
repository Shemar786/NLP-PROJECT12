"""Immutable provenance, durable JSONL resume, and experiment invariants."""
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def bind_config(path, config):
    config = json.loads(json.dumps(config, default=lambda x: x.item()))
    config['protocol_sha256'] = fingerprint(config)
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f'Immutable configuration changed: {path}. Use a new run directory.')
    else:
        atomic_json(path, config)
    return config['protocol_sha256']


def records(path):
    """Recover only a torn final record; reject corruption anywhere else."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    result = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('JSONL record is not an object')
            result.append(row)
        except (ValueError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b'\n'):
                raise ValueError(f'Corrupt record in {path}, line {i+1}')
            backup = path.with_name(path.name + '.torn.' + hashlib.sha256(raw).hexdigest()[:12])
            if not backup.exists():
                backup.write_bytes(raw)
            with path.open('wb') as f:
                f.write(b''.join(lines[:i]))
                f.flush()
                os.fsync(f.fileno())
    if result and path.stat().st_size and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f:
            f.write(b'\n')
            f.flush()
            os.fsync(f.fileno())
    return result


def unique_records(path, key, protocol_sha256=None):
    rows = records(path)
    seen = set()
    for row in rows:
        value = key(row)
        if value in seen:
            raise ValueError(f'Duplicate record in {path}: {value}')
        seen.add(value)
        if protocol_sha256 is not None and row.get('protocol_sha256') != protocol_sha256:
            raise ValueError(f'Resume provenance mismatch in {path}')
    return rows


def coalesce(features, coefficients):
    if len(features) != len(coefficients):
        raise ValueError('Feature/coefficient count mismatch')
    sums = {}
    for j, c in zip(features, coefficients):
        sums[int(j)] = sums.get(int(j), 0.) + float(c)
    ids = sorted(sums)
    return ids, [sums[j] for j in ids]
