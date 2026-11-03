"""Restore licensed data locally and download public, pinned SAE/judge assets."""
import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path
from stage2_protocol import sha256, atomic_json, bind_config


def download_verified(repo, revision, destination, select):
    from huggingface_hub import HfApi, snapshot_download
    destination = Path(destination)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    files = [f for f in info.siblings if select(f.rfilename)]
    if not files:
        raise ValueError('No model assets selected')
    snapshot_download(repo, revision=info.sha, local_dir=str(destination),
                      allow_patterns=[f.rfilename for f in files], max_workers=2)
    checked = []
    for f in files:
        p = destination / f.rfilename
        if p.stat().st_size != f.size:
            raise ValueError('File size mismatch: ' + str(p))
        digest = sha256(p)
        expected = getattr(f.lfs, 'sha256', None) if f.lfs else None
        if expected and digest != expected:
            raise ValueError('Checksum mismatch: ' + str(p))
        checked.append({'file': f.rfilename, 'bytes': p.stat().st_size, 'sha256': digest})
    manifest = {'status': 'verified', 'repo': repo, 'revision': info.sha, 'files': checked}
    atomic_json(destination / 'download_verification.json', manifest)
    atomic_json(destination / 'download_manifest.json', manifest)
    return manifest


def main(config):
    project, run, scratch = [Path(config[k]) for k in ('project', 'run_dir', 'scratch')]
    os.environ['HF_HOME'] = str(scratch / 'huggingface')
    model = Path(config['model_dir'])
    manifest = json.loads((model / 'download_verification.json').read_text())
    if manifest['repo'] != 'google/gemma-2-2b' or manifest['revision'] != config['model_revision']:
        raise ValueError('Gemma revision/provenance mismatch')
    for f in manifest['files']:
        p = model / f['file']
        if p.stat().st_size != f['bytes'] or sha256(p) != f['sha256']:
            raise ValueError('Transferred model file failed verification: ' + str(p))
    original = project / 'results/stage1'
    frozen = json.loads((original / 'esconv/manifest.json').read_text())
    selection = json.loads((original / 'layer_selection.json').read_text())
    layer = selection['steering_layer']
    if layer != config['layer'] or frozen['status'] != 'collected' or frozen['model']['revision'] != config['model_revision']:
        raise ValueError('Stage 1 selection/model mismatch')
    sae = frozen['layers'][str(layer)]['sae']
    if frozen['max_tokens'] != config['max_input_tokens']:
        raise ValueError('Extraction truncation differs from Stage 1')
    archive = project / 'ESConv_Release.zip'
    if sha256(archive) != '44067baa2e3e0036d0e2b85ca1af812c5b7c08e19545111adfa1e0cd347d171f':
        raise ValueError('Unexpected ESConv archive')
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not member.startswith('data/') or Path(member).is_absolute() or '..' in Path(member).parts:
                raise ValueError('Unsafe dataset archive member')
            contents = z.read(member)
            target = project / member
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != contents:
                raise ValueError('Existing dataset file differs: ' + str(target))
            if not target.exists():
                target.write_bytes(contents)
    activation_root = run / 'activations/stage1'
    feature_source = original / 'esconv' / f'features_layer{layer}'
    target = activation_root / 'esconv' / feature_source.name
    target.mkdir(parents=True, exist_ok=True)
    for p in feature_source.iterdir():
        if p.is_file():
            shutil.copy2(p, target / p.name)
    shutil.copy2(original / 'layer_selection.json', activation_root / 'layer_selection.json')
    immutable = {str(p.relative_to(project)): sha256(p) for p in [
        original / 'esconv/manifest.json', original / 'layer_selection.json',
        feature_source / 'feature_sets.json', project / 'results/splits.json',
        project / 'data/processed.json', project / 'data/ESConv.json']}
    bind_config(run / 'input_manifest.json', {'inputs_sha256': immutable,
        'note': 'Original Stage 1 files remain unchanged; missing activation matrices are regenerated in this run only.'})
    sets = json.loads((feature_source / 'feature_sets.json').read_text())
    atomic_json(run / 'scientific_caveats.json', {
        'category_relaxed': sets.get('category_relaxed', {}),
        'intensity_pos_relaxed': sets.get('intensity_pos_relaxed'),
        'intensity_neg_relaxed': sets.get('intensity_neg_relaxed'),
        'intensity_status': 'exploratory fallback candidates; no validated intensity features in the Stage 1 ESConv summary',
        'scope': 'ESConv steering; Dutch transfer generation is not implemented by this runner',
        'automated_judge': 'Secondary proxy; human ratings remain required',
        'legacy_stage2': 'Not reused: legacy outputs mix SD and active-mean settings without per-row provenance.'})
    download_verified(sae['repo'], sae['revision'], config['sae_dir'],
                      lambda n: n in (sae['folder'] + '/params.npz', 'README.md'))
    from huggingface_hub import HfApi
    judge_pin = run / 'judge_revision.json'
    if judge_pin.exists():
        judge_revision = json.loads(judge_pin.read_text())['revision']
    else:
        judge_revision = HfApi().model_info(config['judge_repo']).sha
        atomic_json(judge_pin, {'repo': config['judge_repo'], 'revision': judge_revision})
    download_verified(config['judge_repo'], judge_revision, config['judge_dir'],
        lambda n: '/' not in n and (n.endswith(('.safetensors', '.json', '.model')) or n in ('merges.txt', 'vocab.txt', 'README.md', 'LICENSE')))
    print('All model/data assets verified', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    main(json.loads(Path(p.parse_args().config).read_text()))
