"""Gemma 2 2B + Gemma Scope residual SAE loading, residual hooks, and SAE-feature steering.

Pinned revisions match run_gemma_pilot.py. Layers 5/12/19 use the restored checkpoints;
any other layer uses the released 16k checkpoint whose average L0 is closest to --target-l0.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import json,re
import numpy as np
import torch
from run_gemma_pilot import JumpReLU,CHECKPOINTS

MODEL_REPO='google/gemma-2-2b';MODEL_REVISION='c5ebcd40d208330abc697524c919956e692655cf'
SAE_REPO='google/gemma-scope-2b-pt-res';SAE_REVISION='fd571b47c1c64851e9b1989792367b9babb4af63'
DTYPES={'float16':torch.float16,'bfloat16':torch.bfloat16,'float32':torch.float32}

def add_model_args(p):
    p.add_argument('--device',default='auto',help='auto|cpu|cuda|cuda:N|mps')
    p.add_argument('--dtype',choices=list(DTYPES),default='float16',help='model weights; SAE math is always float32')
    p.add_argument('--model-dir',help='Local official Gemma files with download_manifest.json (default: pinned Hub revision)')
    p.add_argument('--sae-dir',help='Local Gemma Scope folder restored by restore_release_weights.py')
    p.add_argument('--target-l0',type=float,default=75,help='SAE sparsity target for layers without a pinned checkpoint')
    p.add_argument('--cpu-threads',type=int,default=int(os.environ.get('CPU_THREADS',8)))

def resolve_device(name):
    if name=='auto':return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose cpu')
    if name=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable; choose cpu')
    return name

def synchronize(device):
    if device.startswith('cuda'):torch.cuda.synchronize()
    elif device=='mps':torch.mps.synchronize()

def load_gemma(args,device):
    """Returns tokenizer, eval model, and provenance (repo revision)."""
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(args.cpu_threads)
    if args.model_dir:
        local=Path(args.model_dir).resolve()
        provenance_path=local/'download_verification.json'
        if not provenance_path.exists():provenance_path=local/'download_manifest.json'
        provenance=json.loads(provenance_path.read_text())
        if provenance['repo']!=MODEL_REPO and not provenance.get('test_only'):raise ValueError('Unexpected model provenance')
        if not provenance.get('test_only') and provenance['revision']!=MODEL_REVISION:raise ValueError('Model revision does not match Stage 1')
        source,options,revision=str(local),{'local_files_only':True},provenance['revision']
    else:
        from huggingface_hub import hf_hub_download
        hf_hub_download(MODEL_REPO,'config.json',revision=MODEL_REVISION)  # fails fast without licensed access
        source,options,revision=MODEL_REPO,{'revision':MODEL_REVISION},MODEL_REVISION
    tok=AutoTokenizer.from_pretrained(source,**options)
    model=AutoModelForCausalLM.from_pretrained(source,dtype=DTYPES[args.dtype],attn_implementation='eager',**options).to(device).eval()
    return tok,model,{'repo':MODEL_REPO,'revision':revision,'dtype':args.dtype,'device':device}

def sae_folder(layer,args):
    if layer in CHECKPOINTS:return f'layer_{layer}/width_16k/{CHECKPOINTS[layer]}'
    if args.sae_dir:
        options=[p.parent.relative_to(Path(args.sae_dir)).as_posix() for p in Path(args.sae_dir).glob(f'layer_{layer}/width_16k/average_l0_*/params.npz')]
    else:
        from huggingface_hub import list_repo_files
        options=sorted({f.rsplit('/',1)[0] for f in list_repo_files(SAE_REPO,revision=SAE_REVISION) if re.fullmatch(fr'layer_{layer}/width_16k/average_l0_\d+/params.npz',f)})
    if not options:raise ValueError(f'No 16k Gemma Scope checkpoint for layer {layer}')
    return min(options,key=lambda f:abs(int(f.rsplit('_',1)[1])-args.target_l0))

def load_sae(layer,args,device):
    folder=sae_folder(layer,args)
    if args.sae_dir:
        root=Path(args.sae_dir).resolve();provenance=json.loads((root/'download_manifest.json').read_text())
        if provenance['repo']!=SAE_REPO and not provenance.get('test_only'):raise ValueError('Unexpected SAE provenance')
        path,revision=root/folder/'params.npz',provenance['revision']
    else:
        from huggingface_hub import hf_hub_download
        path,revision=hf_hub_download(SAE_REPO,folder+'/params.npz',revision=SAE_REVISION),SAE_REVISION
    with np.load(path) as p:sae=JumpReLU({k:p[k] for k in p.files},device)
    return sae,{'repo':SAE_REPO,'revision':revision,'folder':folder,'width':int(sae.p['W_enc'].shape[1])}

def decoder_layers(model):return model.model.layers

def hidden_of(output):return output[0] if isinstance(output,tuple) else output

def with_hidden(output,hidden):return (hidden,*output[1:]) if isinstance(output,tuple) else hidden

class Steerer:
    """Adds (z'_j - z_j) W_dec[j] for selected SAE features j at one residual site.

    Per row: feature ids (padded with -1) and coefficients in SD units; z'_j = max(z_j + c_j*sd_j, 0),
    so the SAE reconstruction error is preserved and suppression never goes below zero.
    Applied to the last prompt position during prefill and to every generated position.
    """
    def __init__(self,sae,module,sd):
        self.sae=sae;self.sd=torch.as_tensor(sd,dtype=torch.float32,device=sae.p['W_enc'].device);self.idx=None
        self.handle=module.register_forward_hook(self.hook)
    def set(self,idx,coef):
        dev=self.sd.device
        if idx is not None:
            if np.asarray(idx).shape!=np.asarray(coef).shape:raise ValueError('Feature/coefficient shape mismatch')
            for row in np.asarray(idx):
                valid=row[row>=0]
                if len(valid)!=len(set(valid.tolist())):raise ValueError('Repeated feature IDs must be coalesced before steering')
        self.idx=None if idx is None else torch.as_tensor(idx,dtype=torch.long,device=dev)
        self.coef=None if coef is None else torch.as_tensor(coef,dtype=torch.float32,device=dev)
        self.delta_norm=[];self.dz=[]
    def hook(self,_module,_inputs,output):
        if self.idx is None or self.idx.shape[1]==0:return None
        h=hidden_of(output);site=h[:,-1:] if h.shape[1]>1 else h
        valid=(self.idx>=0).float();ii=self.idx.clamp(min=0)
        x=site.float()
        pre=torch.einsum('bpd,bmd->bpm',x,self.sae.p['W_enc'].T[ii])+self.sae.p['b_enc'][ii][:,None]
        z=torch.relu(pre)*(pre>self.sae.p['threshold'][ii][:,None])
        target=torch.clamp(z+(self.coef*self.sd[ii])[:,None],min=0)
        dz=(target-z)*valid[:,None]
        delta=torch.einsum('bpm,bmd->bpd',dz,self.sae.p['W_dec'][ii])
        self.delta_norm.append(delta.norm(dim=-1).mean(1).cpu());self.dz.append(dz.abs().sum(-1).mean(1).cpu())
        h=h.clone();h[:,-site.shape[1]:]+=delta.to(h.dtype)
        return with_hidden(output,h)
    def stats(self):
        if not self.delta_norm:return None
        return torch.stack(self.delta_norm).mean(0).tolist(),torch.stack(self.dz).mean(0).tolist()
    def remove(self):self.handle.remove()
