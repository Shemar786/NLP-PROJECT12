"""Recreate the private runtime using the server's existing Torch installation."""
import os, subprocess
from pathlib import Path

root=Path('/var/tmp/sjstewart-nlp-stage2')
root.mkdir(exist_ok=True,mode=0o700);os.chmod(root,0o700)
base=Path('/home/sjstewart/cnn_env/bin/python')
if not base.is_file():raise SystemExit('Existing server Torch environment is unavailable; select a compatible base Python first.')
subprocess.run([str(base),'-m','venv','--system-site-packages',str(root/'venv')],check=True)
site=next((root/'venv/lib').glob('python*/site-packages'))
(site/'existing_torch.pth').write_text('import sys; sys.path.insert(0, '+repr('/home/sjstewart/cnn_env/lib/python3.12/site-packages')+')\n')
subprocess.run([str(root/'venv/bin/pip'),'install','transformers==4.57.6','huggingface-hub==0.36.0',
    'sentencepiece==0.2.2','safetensors==0.8.0'],check=True)
print('Runtime ready. The model files must also be present before resuming.')
