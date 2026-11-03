"""Download and verify the immutable Gemma revision recorded by Stage 1."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/var/tmp/sjstewart-nlp-stage2')
os.environ['HF_HOME'] = str(ROOT / 'huggingface')

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, snapshot_download
from safetensors import safe_open

REPO = 'google/gemma-2-2b'
REVISION = 'c5ebcd40d208330abc697524c919956e692655cf'
DEST = ROOT / 'models' / 'google--gemma-2-2b-verified'


def main():
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(ROOT, 0o700)
    # Confirm gated-file authorization before creating incomplete model artifacts.
    get_hf_file_metadata(hf_hub_url(REPO, 'config.json', revision=REVISION))
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError('Unexpected model revision')
    files = [s for s in info.siblings if '/' not in s.rfilename and s.rfilename != '.gitattributes']
    print(f'Downloading {REPO}@{REVISION} to {DEST}', flush=True)
    snapshot_download(REPO, revision=REVISION, local_dir=str(DEST),
                      allow_patterns=[s.rfilename for s in files], max_workers=2)
    verified = []
    for entry in files:
        path = DEST / entry.rfilename
        size = path.stat().st_size
        if size != entry.size:
            raise RuntimeError(f'Incorrect file size: {entry.rfilename}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        sha = digest.hexdigest()
        expected = getattr(entry.lfs, 'sha256', None) if entry.lfs else None
        if expected and sha != expected:
            raise RuntimeError(f'Incorrect SHA256: {entry.rfilename}')
        verified.append({'file': entry.rfilename, 'bytes': size, 'sha256': sha,
                         'matches_hub_lfs_sha256': sha == expected if expected else None})
        print(f'Verified {entry.rfilename}: {size} bytes', flush=True)
    index = json.loads((DEST / 'model.safetensors.index.json').read_text())
    expected_keys = index['weight_map']
    for shard in sorted(set(expected_keys.values())):
        with safe_open(str(DEST / shard), framework='pt', device='cpu') as weights:
            keys = set(weights.keys())
        if keys != {key for key, filename in expected_keys.items() if filename == shard}:
            raise RuntimeError(f'Checkpoint index mismatch: {shard}')
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(str(DEST), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(DEST), local_files_only=True)
    if config.model_type != 'gemma2' or not tokenizer.encode('Model download verification.'):
        raise RuntimeError('Model configuration/tokenizer verification failed')
    manifest = {'status': 'verified', 'repo': REPO, 'revision': REVISION,
                'completed_utc': datetime.now(timezone.utc).isoformat(),
                'path': str(DEST), 'files': verified,
                'tensor_count': len(expected_keys), 'tokenizer_load': 'passed',
                'verification': 'file sizes, LFS SHA256, safetensors headers/index, configuration and tokenizer'}
    (DEST / 'download_verification.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('DOWNLOAD VERIFIED', str(DEST), flush=True)


if __name__ == '__main__':
    main()
