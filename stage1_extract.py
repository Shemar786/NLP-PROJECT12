"""Stage 1a: collect Gemma 2 residual activations and Gemma Scope SAE features for ESConv or EmoTwiCS.

One forward pass per batch captures every requested layer (residual post of zero-indexed decoder blocks; default all).
The residual stream is used because it accumulates every earlier attention/MLP write, so layers are directly
comparable, it is where Stage 2 steers, and Gemma Scope releases residual SAEs for every layer of Gemma 2 2B.
Per example and layer it saves SAE mean/max/nonzero-frequency/last-token pooling over content tokens
(BOS and padding excluded) as sparse matrices, residual mean/last vectors, and diagnostics
(reconstruction error, L0, residual norm, truncation). Token-level SAE statistics on training
examples (mean, SD, activation frequency) are saved for SD-unit steering in Stage 2.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,json,time
import numpy as np
from scipy import sparse
import torch
from emotion_common import load_dataset,stage1_dir,write_json,SPLITS
from gemma_sae import add_model_args,resolve_device,load_gemma,load_sae,decoder_layers,hidden_of,synchronize

class StopForward(Exception):pass

def choose_rows(ds,limit,seed):
    """All examples in a split, or a balanced subset of `limit` per single-label stratum and split."""
    rows=np.where(np.isin(ds.split,SPLITS))[0]
    if limit==0:return rows
    rng=np.random.default_rng(seed);chosen=[]
    for split in SPLITS:
        for label in sorted(set(ds.single[rows])):
            c=rows[(ds.split[rows]==split)&(ds.single[rows]==label)].copy();rng.shuffle(c);chosen.extend(c[:limit])
    return np.array(sorted(chosen))

def main(args):
    device=resolve_device(args.device);out=stage1_dir(args.dataset);out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset(args.dataset,args.seed);rows=choose_rows(ds,args.limit,args.seed)
    tok,model,model_info=load_gemma(args,device);tok.padding_side='right'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    blocks=decoder_layers(model);n_layers=len(blocks)
    args.layers=list(range(n_layers)) if args.layers==['all'] else sorted({int(l) for l in args.layers})
    if any(not 0<=l<n_layers for l in args.layers):raise ValueError(f'Layers must be in 0..{n_layers-1}')
    saes={};manifest={'status':'collecting','dataset':args.dataset,'split_seed':args.seed,'limit_per_stratum_per_split':args.limit,'max_tokens':args.max_tokens,
        'batch_size':args.batch_size,'model':model_info,'layers':{},'ids':ds.ids[rows].tolist(),'splits':ds.split[rows].tolist(),
        'pooling':'content tokens (BOS and padding excluded); sae mean/max/frequency/last; residual mean/last','hook':'zero-indexed decoder block output (residual post)'}
    for layer in args.layers:
        saes[layer],info=load_sae(layer,args,device);manifest['layers'][str(layer)]={'sae':info}
        if saes[layer].p['W_enc'].shape[0]!=model.config.hidden_size:raise ValueError('SAE width does not match model hidden size')
    captured={};last_layer=max(args.layers)
    def make_hook(layer):
        def hook(_m,_i,output):
            captured[layer]=hidden_of(output).detach()
            if layer==last_layer and not captured.get('full'):raise StopForward
        return hook
    handles=[blocks[l].register_forward_hook(make_hook(l)) for l in args.layers]
    store={l:{k:[] for k in ['sae_mean','sae_max','sae_frequency','sae_last','residual_mean','residual_last','diag']} for l in args.layers}
    width={l:saes[l].p['W_enc'].shape[1] for l in args.layers}
    stats={l:{'sum':torch.zeros(width[l],dtype=torch.float64,device=device),'sumsq':torch.zeros(width[l],dtype=torch.float64,device=device),
              'active':torch.zeros(width[l],dtype=torch.float64,device=device),'tokens':0} for l in args.layers}
    # Length-sorted batches reduce padding; results are written back in `rows` order.
    lengths=np.array([len(ds.texts[i]) for i in rows]);order=np.argsort(lengths,kind='stable')
    is_train=ds.split[rows]=='train';start=time.perf_counter();results={}
    try:
        with torch.inference_mode():
            for b in range(0,len(order),args.batch_size):
                batch=order[b:b+args.batch_size];texts=[ds.texts[rows[j]] for j in batch]
                full_len=[len(t) for t in tok(texts)['input_ids']]
                inp=tok(texts,return_tensors='pt',padding=True,truncation=True,max_length=args.max_tokens).to(device)
                content=inp['attention_mask'].bool()
                if tok.bos_token_id is not None:content&=inp['input_ids']!=tok.bos_token_id
                if (content.sum(1)==0).any():raise ValueError('An example has no content tokens')
                check=b==0;captured.clear();captured['full']=check
                try:output=model.model(**inp,use_cache=False,output_hidden_states=check)
                except StopForward:output=None
                cm=content.unsqueeze(-1).float();n=cm.sum(1);last=content.long().cumsum(1).argmax(1);ar=torch.arange(len(batch),device=device)
                for layer in args.layers:
                    h=captured[layer]
                    if check and layer+1<n_layers:
                        ref=output.hidden_states[layer+1];diff=float((h-ref).abs().max())
                        if not torch.allclose(h,ref,rtol=1e-4,atol=1e-5):raise RuntimeError(f'Hook alignment failed at layer {layer}: {diff}')
                        manifest['layers'][str(layer)]['hook_alignment_max_abs_difference']=diff
                    x=h.float();f=saes[layer].encode(x);rec=saes[layer].decode(f)
                    if not all(torch.isfinite(a[content]).all() for a in (x,f,rec)):raise RuntimeError(f'Nonfinite activations at layer {layer}; try --dtype bfloat16 or float32')
                    s=store[layer];fm=f*cm
                    s['sae_mean'].append(sparse.csr_matrix((fm.sum(1)/n).cpu().numpy()));s['sae_max'].append(sparse.csr_matrix(fm.amax(1).cpu().numpy()))
                    s['sae_frequency'].append(sparse.csr_matrix((((f>0).float()*cm).sum(1)/n).cpu().numpy()));s['sae_last'].append(sparse.csr_matrix(f[ar,last].cpu().numpy()))
                    s['residual_mean'].append(((x*cm).sum(1)/n).cpu().numpy().astype(np.float32));s['residual_last'].append(x[ar,last].cpu().numpy().astype(np.float32))
                    err=((rec-x).square().sum(-1)*content).sum(1)/((x-(x*cm).sum(1,keepdim=True)/n[:,None]).square().sum(-1)*content).sum(1).clamp_min(1e-12)
                    rel=((rec-x).square().sum(-1)*content).sum(1)/(x.square().sum(-1)*content).sum(1).clamp_min(1e-12)
                    l0=(((f>0).sum(-1)).float()*content).sum(1)/n.squeeze(1);norm=(x.norm(dim=-1)*content).sum(1)/n.squeeze(1)
                    for k,j in enumerate(batch):
                        s['diag'].append({'id':ds.ids[rows[j]],'split':ds.split[rows[j]],'tokens':int(inp['attention_mask'][k].sum()),'original_tokens':full_len[k],
                            'truncated':full_len[k]>args.max_tokens,'relative_squared_error':float(rel[k]),'fvu':float(err[k]),'l0':float(l0[k]),'residual_norm':float(norm[k])})
                    train_mask=content&torch.as_tensor(is_train[batch],device=device)[:,None]
                    ft=f[train_mask].double();st=stats[layer]
                    st['sum']+=ft.sum(0);st['sumsq']+=ft.square().sum(0);st['active']+=(ft>0).sum(0);st['tokens']+=int(train_mask.sum())
                synchronize(device)
                done=min(b+args.batch_size,len(order))
                if done//args.batch_size%20==0 or done==len(order):print(f'{args.dataset} {done}/{len(order)} examples {time.perf_counter()-start:.0f}s',flush=True)
    finally:
        for hd in handles:hd.remove()
    inverse=np.argsort(order)
    for layer in args.layers:
        folder=out/f'layer_{layer}';folder.mkdir(exist_ok=True);s=store[layer]
        for k in ['sae_mean','sae_max','sae_frequency','sae_last']:sparse.save_npz(folder/f'{k}.npz',sparse.vstack(s[k]).tocsr()[inverse])
        for k in ['residual_mean','residual_last']:np.save(folder/f'{k}.npy',np.concatenate(s[k])[inverse])
        diag=[s['diag'][i] for i in inverse]
        with open(folder/'diagnostics.csv','w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(diag[0]));w.writeheader();w.writerows(diag)
        st=stats[layer];np.savez(folder/'token_stats.npz',sum=st['sum'].cpu().numpy(),sumsq=st['sumsq'].cpu().numpy(),active=st['active'].cpu().numpy(),tokens=st['tokens'])
        manifest['layers'][str(layer)].update({'mean_fvu':float(np.mean([d['fvu'] for d in diag])),'mean_relative_squared_error':float(np.mean([d['relative_squared_error'] for d in diag])),
            'mean_l0':float(np.mean([d['l0'] for d in diag])),'truncated_fraction':float(np.mean([d['truncated'] for d in diag])),'train_tokens':st['tokens']})
    manifest['status']='collected';manifest['elapsed_seconds']=time.perf_counter()-start
    if device.startswith('cuda'):manifest['peak_cuda_memory_gb']=torch.cuda.max_memory_allocated()/2**30
    write_json(out/'manifest.json',manifest);print('Saved',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['esconv','emotwics'],required=True)
    p.add_argument('--layers',nargs='+',default=['all'],help="zero-indexed decoder blocks, or 'all' (0-25 for Gemma 2 2B)")
    p.add_argument('--limit',type=int,default=0,help='examples per stratum per split; 0 = all')
    p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--seed',type=int,default=42)
    add_model_args(p);main(p.parse_args())
