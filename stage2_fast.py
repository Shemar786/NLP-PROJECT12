"""Equivalent masked teacher forcing and append-only reuse-first checkpoints."""
import json
import os
import time
from pathlib import Path
import torch


class Journal:
    """Keep immutable completed records; recover only a truncated final append."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = {}
        if self.path.exists():
            data = self.path.read_bytes()
            lines = data.splitlines(keepends=True)
            offset = 0
            for i, line in enumerate(lines):
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if i != len(lines) - 1 or line.endswith(b'\n'):
                        raise ValueError(f'Invalid interior record: {self.path}:{i+1}')
                    backup = self.path.with_name(self.path.name + f'.truncated.{time.time_ns()}.bak')
                    backup.write_bytes(data)
                    with self.path.open('r+b') as stream:
                        stream.truncate(offset)
                    break
                key = record['key']
                if key in self.records:
                    raise ValueError(f'Duplicate journal key: {key}')
                self.records[key] = record
                offset += len(line)
            if self.records and self.path.stat().st_size and not self.path.read_bytes().endswith(b'\n'):
                with self.path.open('ab') as stream:
                    stream.write(b'\n')

    def add(self, record):
        key = record['key']
        if key in self.records:
            if self.records[key] != record:
                raise ValueError('Refusing to overwrite completed record ' + key)
            return
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
        self.records[key] = record


def batched_token_scores(model, device, sequences, steer, profiles, pad_token_id):
    """(prefix, targets) -> per-target log likelihood, one forward per batch.

    Prompt positions before its last token are unsteered. The last prefix token
    and every consumed continuation position are steered. Padding is never steered.
    This matches token_scores with a KV cache, rather than steering the whole prompt.
    """
    if not sequences:
        return []
    width = max(len(prefix) + len(targets) - 1 for prefix, targets in sequences)
    batch = len(sequences)
    ids = torch.full((batch, width), pad_token_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    positions = torch.zeros_like(ids, dtype=torch.bool)
    max_features = max((len(p['features']) for p in profiles), default=0)
    features = torch.full((batch, max_features), -1, dtype=torch.long, device=device)
    coefficients = torch.zeros((batch, max_features), device=device)
    for i, ((prefix, targets), profile) in enumerate(zip(sequences, profiles)):
        if not prefix or not targets:
            raise ValueError('Nonempty prefix and targets required')
        sequence = prefix + targets[:-1]
        ids[i, :len(sequence)] = torch.tensor(sequence, device=device)
        attention[i, :len(sequence)] = 1
        positions[i, len(prefix)-1:len(sequence)] = True
        f = profile['features']
        if f:
            features[i, :len(f)] = torch.tensor(f, device=device)
            coefficients[i, :len(f)] = torch.tensor(profile['coefficients'], device=device)
    steer.set(features if max_features else None, coefficients if max_features else None)
    steer.position_mask = positions
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, attention_mask=attention, use_cache=False,
                        position_ids=(attention.cumsum(1)-1).clamp(min=0))
            scores = []
            for i, (prefix, targets) in enumerate(sequences):
                logits = out.logits[i, len(prefix)-1:len(prefix)-1+len(targets)].float()
                target = torch.tensor(targets, device=device)
                values = logits.gather(1, target[:, None]).squeeze(1) - logits.logsumexp(-1)
                scores.append(values.cpu().tolist())
        return scores
    finally:
        steer.position_mask = None


def check_equivalence(model, device, tok, steer, profile, tolerance=.03):
    from stage2_capability import token_scores
    prefix = tok('A short example of ordinary language:', add_special_tokens=True)['input_ids']
    targets = tok(' a useful test.', add_special_tokens=False)['input_ids']
    steer.set([profile['features']] if profile['features'] else None,
              [profile['coefficients']] if profile['features'] else None)
    sequential = token_scores(model, device, prefix, targets)
    batch = batched_token_scores(model, device, [(prefix, targets)], steer, [profile], tok.pad_token_id or tok.eos_token_id)[0]
    difference = max(abs(a-b) for a,b in zip(sequential,batch))
    if difference > tolerance:
        raise ValueError(f'Batched/sequential log probability mismatch {difference:.6g} > {tolerance}; use sequential scoring')
    return {'max_token_logprob_difference': difference, 'tolerance': tolerance,
            'tokens': len(targets), 'profile': profile.get('profile', '')}
