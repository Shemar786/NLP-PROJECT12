"""Real-weight CPU check before queueing full GPU experiments; no evaluation claims."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from gemma_sae import load_gemma, load_sae, decoder_layers, hidden_of, Steerer
from stage2_protocol import atomic_json


def main(config):
    args = SimpleNamespace(model_dir=config['model_dir'], sae_dir=config['sae_dir'],
                           dtype='float16', cpu_threads=4, target_l0=75)
    tok, model, provenance = load_gemma(args, 'cpu')
    sae, sae_info = load_sae(config['layer'], args, 'cpu')
    inputs = tok('I feel anxious about my upcoming exam.', return_tensors='pt')
    captured = {}
    block = decoder_layers(model)[config['layer']]
    handle = block.register_forward_hook(lambda m, i, o: captured.update(x=hidden_of(o).detach().clone()))
    with torch.inference_mode():
        baseline = model(**inputs, output_hidden_states=True, use_cache=False)
        x = captured['x']
        reference = baseline.hidden_states[config['layer']+1]
        difference = float((x-reference).abs().max())
        if not torch.allclose(x, reference, rtol=1e-4, atol=1e-5):
            raise RuntimeError('Residual hook is not aligned')
        z = sae.encode(x.float())
        reconstruction = sae.decode(z)
        if not all(torch.isfinite(v).all() for v in (x, z, reconstruction, baseline.logits)):
            raise RuntimeError('Nonfinite pilot tensors')
        steering = Steerer(sae, block, np.ones(z.shape[-1]))
        feature = int(z[0, -1].argmax())
        steering.set([[feature]], [[0.]])
        neutral = model(**inputs, use_cache=False)
        zero_difference = float((neutral.logits-baseline.logits).abs().max())
        if zero_difference != 0:
            raise RuntimeError('Zero-strength steering changes model outputs')
        steering.set([[feature]], [[1.]])
        changed = model(**inputs, use_cache=False)
        if not torch.isfinite(changed.logits).all() or steering.stats()[0][0] <= 0:
            raise RuntimeError('Nonzero intervention failed')
        steering.remove()
    handle.remove()
    atomic_json(Path(config['run_dir'])/'technical_check.json', {
        'status': 'passed', 'device': 'cpu', 'model': provenance, 'sae': sae_info,
        'hook_alignment_max_abs_difference': difference,
        'zero_strength_logit_max_abs_difference': zero_difference,
        'nonzero_strength_logit_max_abs_difference': float((changed.logits-baseline.logits).abs().max()),
        'input_tokens': int(inputs['input_ids'].shape[1]),
        'note': 'Technical check only; not an empathy evaluation or research result.'})
    print('Real-weight hook/neutral/nonzero steering checks passed', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    main(json.loads(Path(p.parse_args().config).read_text()))
