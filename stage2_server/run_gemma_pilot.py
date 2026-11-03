"""Gemma Scope activation collector. Requires licensed Gemma access.

Not yet validated against real Gemma weights. Run --self-test locally first.
This collects representations; it does not claim steering or human evaluation.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse,json,time,gc,resource,sys
import numpy as np
import torch

CHECKPOINTS={5:'average_l0_68',12:'average_l0_82',19:'average_l0_73'}

def synchronize(device):
    if device=='mps':torch.mps.synchronize()

def peak_rss_bytes():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)

class JumpReLU:
    def __init__(self, params, device='cpu'):
        self.p={('W_'+k[2:] if k.startswith('w_') else k):torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in params.items()}
        for k in ['W_enc','W_dec','b_enc','b_dec','threshold']:
            if k not in self.p: raise ValueError('Missing SAE parameter '+k)
        if 'scaling_factor' in self.p and not torch.allclose(self.p['scaling_factor'],torch.ones_like(self.p['scaling_factor'])):
            raise ValueError('Nontrivial scaling_factor requires separate implementation')
    def encode(self,x):
        # Gemma Scope does not subtract b_dec before encoding.
        pre=x.float()@self.p['W_enc']+self.p['b_enc']
        return torch.relu(pre)*(pre>self.p['threshold'])
    def decode(self,f):return f@self.p['W_dec']+self.p['b_dec']

def self_test():
    s=JumpReLU({'W_enc':np.eye(2),'W_dec':np.eye(2),'b_enc':np.zeros(2),'b_dec':np.ones(2),'threshold':np.array([.5,.5])})
    x=torch.tensor([[.5,1.],[-1.,.6]])
    assert torch.allclose(s.encode(x),torch.tensor([[0.,1.],[0.,.6]]))
    assert torch.allclose(s.decode(s.encode(x)),torch.tensor([[1.,2.],[1.,1.6]]))
    print('PASS synthetic JumpReLU threshold and decoder checks; real model not tested')

def main(args):
    if args.self_test:self_test();return
    if args.limit<0:raise ValueError('limit must be nonnegative')
    if args.max_tokens<2:raise ValueError('max_tokens must include BOS and at least one content token')
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(4)
    device='mps' if args.device=='auto' and torch.backends.mps.is_available() else 'cpu' if args.device=='auto' else args.device
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable; choose CPU')
    mr='c5ebcd40d208330abc697524c919956e692655cf';sr='fd571b47c1c64851e9b1989792367b9babb4af63'
    sae_local=None
    if args.sae_dir:
        sae_local=Path(args.sae_dir).resolve()
        provenance=json.loads((sae_local/'download_manifest.json').read_text())
        if provenance['repo']!='google/gemma-scope-2b-pt-res':raise ValueError('Unexpected SAE provenance')
        sr=provenance['revision']
    if args.model_dir:
        # Optional official files downloaded through the licensed browser session.
        local=Path(args.model_dir).resolve()
        provenance=json.loads((local/'download_manifest.json').read_text())
        if provenance['repo']!='google/gemma-2-2b':raise ValueError('Unexpected model provenance')
        mr=provenance['revision'];model_source=str(local);load_options={'local_files_only':True}
    else:
        # Check gated access before downloading multi-GB weights.
        hf_hub_download('google/gemma-2-2b','config.json',revision=mr)
        model_source='google/gemma-2-2b';load_options={'revision':mr}
    tok=AutoTokenizer.from_pretrained(model_source,**load_options)
    model=AutoModelForCausalLM.from_pretrained(model_source,torch_dtype=torch.float16,attn_implementation='eager',**load_options).to(device).eval()
    rows=json.loads((ROOT/'data/processed.json').read_text());byid={r['id']:r for r in rows}
    splits=json.loads((ROOT/'results/splits.json').read_text())[str(args.seed)]
    # Balanced deterministic subset for technical pilot, or --limit 0 for all.
    rng=np.random.default_rng(args.seed);ids=[];split_names=[]
    for split,allids in splits.items():
        for label in sorted(set(byid[i]['emotion'] for i in allids)):
            candidates=np.array([i for i in allids if byid[i]['emotion']==label]);rng.shuffle(candidates)
            chosen=candidates if args.limit==0 else candidates[:args.limit]
            ids.extend(map(int,chosen));split_names.extend([split]*len(chosen))
    out=ROOT/'results/gemma';out.mkdir(parents=True,exist_ok=True)
    metadata={'status':'collecting','model':'google/gemma-2-2b','model_revision':mr,'sae_repo':'google/gemma-scope-2b-pt-res','sae_revision':sr,'device':device,'dtype':'float16 model float32 SAE','max_tokens':args.max_tokens,'limit_per_category_per_split':args.limit,'seed':args.seed,'ids':ids,'splits':split_names,'pooling':'content token mean max frequency and last; residual mean and last; BOS excluded','hook':'zero-indexed decoder block output (residual post)','layers':{}}
    for layer in args.layers:
        if layer not in CHECKPOINTS:raise ValueError('Supported pilot layers: 5 12 19')
        folder=f'layer_{layer}/width_16k/{CHECKPOINTS[layer]}'
        fn=sae_local/folder/'params.npz' if sae_local else hf_hub_download('google/gemma-scope-2b-pt-res',folder+'/params.npz',revision=sr)
        with np.load(fn) as p:sae=JumpReLU({k:p[k] for k in p.files},device)
        assert sae.p['W_enc'].shape==(2304,16384)
        features=[];maxima=[];frequencies=[];last_features=[];residual_mean=[];residual_last=[];diagnostics=[];synchronize(device);start=time.perf_counter();captured=[]
        def hook(_module,_inputs,output):
            h=output[0] if isinstance(output,tuple) else output
            captured.append(h.detach())
        handle=model.model.layers[layer].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                for j,i in enumerate(ids):
                    captured.clear();full=tok(byid[i]['text'],return_tensors='pt')
                    inp=tok(byid[i]['text'],return_tensors='pt',truncation=True,max_length=args.max_tokens).to(device)
                    synchronize(device);sample_start=time.perf_counter()
                    # Validate hook against the next block's input on the first example.
                    # Layer 19 is not the final block, so final RMSNorm cannot affect this check.
                    output=model.model(**inp,use_cache=False,output_hidden_states=(j==0))
                    assert len(captured)==1
                    if j==0:
                        reference=output.hidden_states[layer+1]
                        difference=float((captured[0]-reference).abs().max().item())
                        if not torch.allclose(captured[0],reference,rtol=1e-4,atol=1e-5):
                            raise RuntimeError(f'Hook alignment failed: maximum difference {difference}')
                        metadata['layers'][str(layer)]={'hook_alignment_max_abs_difference':difference}
                    x=captured[0][0,1:].float();f=sae.encode(x);rec=sae.decode(f)
                    if not all(torch.isfinite(a).all() for a in (x,f,rec)):raise RuntimeError('Nonfinite model/SAE output')
                    features.append(f.mean(0).cpu().numpy());maxima.append(f.max(0).values.cpu().numpy());frequencies.append((f>0).float().mean(0).cpu().numpy())
                    last_features.append(f[-1].cpu().numpy());residual_mean.append(x.mean(0).cpu().numpy());residual_last.append(x[-1].cpu().numpy())
                    rel=float(((rec-x).square().sum()/x.square().sum().clamp_min(1e-12)).item())
                    synchronize(device)
                    diagnostics.append({'id':i,'tokens':len(inp['input_ids'][0]),'original_tokens':len(full['input_ids'][0]),'truncated':len(full['input_ids'][0])>args.max_tokens,'relative_squared_reconstruction_error':rel,'mean_active_features':float((f>0).sum(-1).float().mean().item()),'mean_residual_norm':float(x.norm(dim=-1).mean().item()),'elapsed_seconds':time.perf_counter()-sample_start,'peak_process_rss_bytes':peak_rss_bytes()})
                    del output,x,f,rec
                    if (j+1)%10==0:print(f'layer {layer} {j+1}/{len(ids)}',flush=True)
        finally:handle.remove()
        np.savez_compressed(out/f'layer_{layer}.npz',mean=np.stack(features),max=np.stack(maxima),frequency=np.stack(frequencies),last=np.stack(last_features),residual_mean=np.stack(residual_mean),residual_last=np.stack(residual_last),ids=np.array(ids),splits=np.array(split_names))
        elapsed=time.perf_counter()-start
        metadata['layers'][str(layer)].update({'sae_folder':folder,'elapsed_seconds':elapsed,'content_tokens_per_second':sum(d['tokens']-1 for d in diagnostics)/elapsed,'peak_process_rss_bytes':peak_rss_bytes(),'diagnostics':diagnostics})
        (out/'manifest.json').write_text(json.dumps(metadata,indent=2))
        del sae;captured.clear();gc.collect()
        if device=='mps':torch.mps.empty_cache()
    metadata['status']='collected'
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2))
    print('Saved activation pilot',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--layers',nargs='+',type=int,default=[5,12,19]);p.add_argument('--limit',type=int,default=5,help='per category per split; 0 for full dataset')
    p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--model-dir',help='Optional local directory of official licensed model files with download_manifest.json')
    p.add_argument('--sae-dir',help='Optional local directory restored from the verified SAE release')
    main(p.parse_args())
