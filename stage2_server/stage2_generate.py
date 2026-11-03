"""Stage 2a: emotion-aware activation steering of Gemma 2 2B responses on ESConv.

A fixed few-shot emotional-support prompt (examples from training conversations only, no emotion labels)
is shared by every condition; decoding is greedy with fixed length and stopping rules. Conditions:
  none                 no intervention
  prompt_gt            explicit ground-truth emotion/intensity in the prompt (reference, no steering)
  category_oracle      gold-label category features (oracle diagnostic)
  category_predicted   category features of the Stage-1 probe's predicted label (deployment-like)
  intensity            intensity features (+alpha on positively, -alpha on negatively correlated features)
  combined             category_predicted + intensity
  shuffled_label       features selected with shuffled training labels, for the predicted label
  random_<s>           random features matched to category_predicted in count, activation-frequency bin,
                       and expected perturbation norm (five sets by default)
Steering at the validation-selected layer sets z'_j = max(z_j + alpha*u_j, 0) (u = training SD, or --unit active_mean) for selected features and adds
(z'_j - z_j) W_dec[j] at the last prompt token and every generated token (reconstruction error preserved).
--split validation sweeps alpha; --split test reads the frozen per-condition alpha from frozen_config.json.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from emotion_common import (load_dataset,aligned,load_manifest,load_features,load_token_stats,stage1_dir,STAGE1,STAGE2,ROOT,write_json,
    category_ranking,category_model,category_metrics,dense)
from gemma_sae import add_model_args,resolve_device,load_gemma,load_sae,decoder_layers,Steerer
from stage2_protocol import bind_config,unique_records,coalesce,sha256

STEERED=['category_oracle','category_predicted','intensity','combined']
EMPATHIC={'Reflection of feelings','Affirmation and Reassurance','Restatement or Paraphrasing'}
HEADER='The following are conversations in which a caring supporter responds to a person who is going through a difficult time.\n\n'

def seeker_message(ds,i):
    """Situation plus opening seeker turns when they say more than a greeting."""
    opening=ds.openings[i].strip()
    return ' '.join(ds.situations[i].split()+(opening.split() if len(opening.split())>3 else []))

def choose_shots(ds,raw,n,seed,exclude):
    rng=np.random.default_rng(seed);train=[i for i in np.where(ds.split=='train')[0] if ds.ids[i] not in exclude];rng.shuffle(train)
    shots=[];used=set()
    for i in train:
        if ds.y[i] in used:continue
        reply=next((t['content'].strip() for t in raw[int(ds.ids[i])]['dialog'] if t['speaker']=='supporter' and t.get('annotation',{}).get('strategy') in EMPATHIC and 12<=len(t['content'].split())<=60),None)
        if reply:
            shots.append({'id':ds.ids[i],'emotion':ds.y[i],'intensity':ds.intensity[i],'seeker':seeker_message(ds,i),'supporter':' '.join(reply.split())});used.add(ds.y[i])
        if len(shots)==n:break
    return shots

def build_prompt(shots,message,emotion=None,intensity=None):
    def tag(e,k):return f'[The seeker feels {e}, intensity {int(k)} out of 5.]\n' if e is not None else ''
    body=''.join(f"{tag(s['emotion'] if emotion else None,s['intensity'])}Seeker: {s['seeker']}\nSupporter: {s['supporter']}\n\n" for s in shots)
    return HEADER+body+f'{tag(emotion,intensity)}Seeker: {message}\nSupporter:'

def stratified_sample(ds,split,n,seed,allowed):
    """Proportional allocation over (emotion, intensity) strata, at least one per emotion; only Stage-1 extracted rows."""
    rows=np.where((ds.split==split)&np.isfinite(ds.intensity)&np.isin(ds.ids,list(allowed)))[0];rng=np.random.default_rng(seed)
    strata={}
    for i in rows:strata.setdefault((ds.y[i],int(ds.intensity[i])),[]).append(i)
    emotions=sorted(set(ds.y[rows]))
    if not len(emotions)<=n<=len(rows):raise ValueError('Sample size must cover every emotion and fit the frozen split')
    keys=sorted(strata);quota={k:n*len(strata[k])/len(rows) for k in keys};take={k:0 for k in keys}
    for e in emotions:take[max((k for k in keys if k[0]==e),key=lambda k:len(strata[k]))]=1
    while sum(take.values())<n:
        k=max((k for k in keys if take[k]<len(strata[k])),key=lambda k:(quota[k]-take[k],-keys.index(k)))
        take[k]+=1
    chosen=[]
    for k in keys:
        c=list(strata[k]);rng.shuffle(c);chosen.extend(c[:take[k]])
    return sorted(chosen,key=lambda i:int(ds.ids[i]))

def predicted_labels(manifest,layer,pooling,rows_ids,ks=(32,128,512)):
    """Stage-1 category probe (training fit, validation-chosen k and C) applied to the sampled inputs."""
    ds=aligned('esconv',manifest);X=load_features('esconv',layer,pooling);idx=ds.split_indices()
    scores=category_ranking(ds,X,idx[0]);best=None
    for k in ks:
        cols=np.argsort(-scores,kind='stable')[:k];cols=cols[np.isfinite(scores[cols])]
        A=dense(X,cols)
        for C in (.01,.1,1.):
            m=category_model(C,False).fit(A[idx[0]],ds.y[idx[0]])
            res={'C':C,'validation':category_metrics(ds,idx[1],m.predict(A[idx[1]]))}
            if best is None or res['validation']['macro_f1']>best[0]['validation']['macro_f1']:best=(res,cols,m)
    res,cols,m=best;rows=ds.index(rows_ids)
    return dict(zip(rows_ids,m.predict(dense(X[rows],cols)))),{'k':int(len(cols)),'C':res['C'],'validation':res['validation']}

class RandomMatcher:
    """Random features with the same count and activation-frequency deciles; scale matches expected norm."""
    def __init__(self,stats,dec_norm,exclude,unit,bins=10):
        freq=stats['frequency'];eligible=(freq>0);eligible[list(exclude)]=False;self.eligible=np.where(eligible)[0]
        edges=np.quantile(freq[self.eligible],np.linspace(0,1,bins+1))
        self.bin=np.clip(np.searchsorted(edges,freq,side='right')-1,0,bins-1)
        self.pools={b:self.eligible[self.bin[self.eligible]==b] for b in range(bins)}
        self.size=lambda S:float(np.sqrt(np.sum((unit[S]*dec_norm[S])**2)))
    def sets(self,selected,n_sets,seed):
        out=[]
        for s in range(n_sets):
            rng=np.random.default_rng(seed*1000+s)
            R=[]
            for j in selected:
                pool=np.setdiff1d(self.pools[self.bin[j]],R)
                if not len(pool):pool=np.setdiff1d(self.eligible,R)
                if not len(pool):raise ValueError('Insufficient unique random control features')
                R.append(int(rng.choice(pool)))
            out.append((R,self.size(selected)/max(self.size(R),1e-12)))
        return out

def main(args):
    device=resolve_device(args.device);manifest=load_manifest('esconv')
    selection=json.loads((STAGE1/'layer_selection.json').read_text()) if (STAGE1/'layer_selection.json').exists() else {}
    layer=args.layer if args.layer is not None else selection.get('steering_layer')
    if layer is None:raise ValueError('No steering layer; run scripts/stage1_select_layers.sh or pass --layer')
    sets=json.loads((stage1_dir('esconv')/f'features_layer{layer}/feature_sets.json').read_text());stats=load_token_stats('esconv',layer)
    out=STAGE2/args.split;out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset('esconv',manifest['split_seed']);raw=json.loads((ROOT/'data/ESConv.json').read_text())
    sample_path=out/'sample.json'
    if sample_path.exists():sample=json.loads(sample_path.read_text())
    else:
        rows=stratified_sample(ds,args.split,args.n,args.seed,set(manifest['ids']));sample={'split':args.split,'ids':[ds.ids[i] for i in rows]};write_json(sample_path,sample)
    rows=ds.index(sample['ids'])
    if sample['split']!=args.split or len(rows)!=args.n or len(set(sample['ids']))!=len(rows) or not np.all(ds.split[rows]==args.split):raise ValueError('Frozen sample mismatch')
    shots_path=STAGE2/'prompt_shots.json'
    if shots_path.exists():shots=json.loads(shots_path.read_text())
    else:shots=choose_shots(ds,raw,args.shots,args.seed,set());write_json(shots_path,shots)
    if len(shots)!=args.shots or not all(ds.split[ds.index([s['id']])[0]]=='train' for s in shots):raise ValueError('Few-shot examples must all come from training')
    predicted,probe_info=predicted_labels(manifest,layer,sets['pooling'],sample['ids'])
    if args.split=='test':
        frozen=json.loads((STAGE2/'frozen_config.json').read_text());alpha_of=frozen['alpha']
        # Test reuses the validation steering unit so frozen alphas keep their meaning.
        val_unit=json.loads((STAGE2/'validation/generation_config.json').read_text()).get('unit_name','sd')
        if args.unit!=val_unit:print(f'Using validation steering unit {val_unit!r} (not {args.unit!r})');args.unit=val_unit
        if frozen['validation_protocol_sha256']!=json.loads((STAGE2/'validation/generation_config.json').read_text())['protocol_sha256']:raise ValueError('Frozen validation provenance mismatch')
        plan=[(c,alpha_of[c]) for c in args.conditions]
    else:
        plan=[(c,a) for c in args.conditions for a in ([0.] if c in ('none','prompt_gt') else args.alphas)]
    random_conditions=[f'random_{s}' for s in range(args.random_sets)]
    if 'random' in args.conditions:plan=[(c,a) for c,a in plan if c!='random']+[(r,a) for c,a in plan if c=='random' for r in random_conditions]
    tok,model,model_info=load_gemma(args,device);tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    sae,sae_info=load_sae(layer,args,device);dec_norm=sae.p['W_dec'].norm(dim=1).cpu().numpy()
    unit=stats[args.unit];steer=Steerer(sae,decoder_layers(model)[layer],unit)
    all_real={j for v in [*sets['category'].values(),sets['intensity_pos'],sets['intensity_neg']] for j in v}
    matcher=RandomMatcher(stats,dec_norm,all_real,unit)
    randoms={i:matcher.sets(sets['category'][predicted[ds.ids[i]]],args.random_sets,int(ds.ids[i])+args.seed) for i in rows}
    config={'layer':layer,'pooling':sets['pooling'],'sae':sae_info,'model':model_info,'k':sets['k'],'unit_name':args.unit,'unit':{'sd':'token-level training SD of SAE activation','active_mean':'training mean SAE activation when active'}[args.unit],
        'decoder_row_norm':{'min':float(dec_norm.min()),'max':float(dec_norm.max()),'mean':float(dec_norm.mean())},'probe':probe_info,
        'decoding':{'greedy':True,'max_new_tokens':args.max_new_tokens,'repetition_penalty':args.repetition_penalty,'stop':'first newline'},
        'plan':plan,'shots':[s['id'] for s in shots],'header':HEADER,
        'sample_ids':sample['ids'],'seed':args.seed,'batch_size':args.batch_size,
        'feature_set_sha256':sha256(stage1_dir('esconv')/f'features_layer{layer}/feature_sets.json'),
        'token_stats_sha256':sha256(stage1_dir('esconv')/f'layer_{layer}/token_stats.npz'),
        'probe_inputs_sha256':sha256(stage1_dir('esconv')/f'layer_{layer}/{sets["pooling"]}.npz'),
        'prompt_shots_sha256':sha256(shots_path),'sample_sha256':sha256(sample_path),
        'source_sha256':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
        'category_relaxed':sets.get('category_relaxed',{}),
        'intensity_features_exploratory':bool(sets.get('intensity_pos_relaxed') or sets.get('intensity_neg_relaxed')),
        'random_norm_matching':'diagonal expected-norm proxy; actual hook perturbation norms recorded'}
    protocol=bind_config(out/'generation_config.json',config)
    gen_path=out/'generations.jsonl';done=set()
    existing=unique_records(gen_path,lambda r:(r['condition'],r['alpha'],r['id']),protocol)
    done={(r['condition'],r['alpha'],r['id']) for r in existing}
    expected={(c,float(a),str(i)) for c,a in plan for i in sample['ids']}
    if not done<=expected:raise ValueError('Unexpected generations in resume file')
    def features_for(cond,i,alpha):
        gold,pred=ds.y[i],predicted[ds.ids[i]]
        if cond=='category_oracle':return sets['category'][gold],[alpha]*len(sets['category'][gold])
        if cond=='category_predicted':return sets['category'][pred],[alpha]*len(sets['category'][pred])
        if cond=='shuffled_label':return sets['shuffled_category'][pred],[alpha]*len(sets['shuffled_category'][pred])
        intens=(sets['intensity_pos']+sets['intensity_neg'],[alpha]*len(sets['intensity_pos'])+[-alpha]*len(sets['intensity_neg']))
        if cond=='intensity':return intens
        if cond=='combined':return sets['category'][pred]+intens[0],[alpha]*len(sets['category'][pred])+intens[1]
        if cond.startswith('random_'):
            R,scale=randoms[i][int(cond.split('_')[1])];return R,[alpha*scale]*len(R)
        return [],[]
    start=time.perf_counter()
    with open(gen_path,'a') as fh:
        for cond,alpha in plan:
            todo=[i for i in rows if (cond,alpha,ds.ids[i]) not in done]
            for b in range(0,len(todo),args.batch_size):
                batch=todo[b:b+args.batch_size];msgs=[seeker_message(ds,i) for i in batch]
                prompts=[build_prompt(shots,m,ds.y[i],ds.intensity[i]) if cond=='prompt_gt' else build_prompt(shots,m) for m,i in zip(msgs,batch)]
                feats=[coalesce(*features_for(cond,i,alpha)) for i in batch];width=max([len(f) for f,_ in feats]+[0])
                idx=np.full((len(batch),width),-1);coef=np.zeros((len(batch),width))
                for r,(f,c) in enumerate(feats):idx[r,:len(f)]=f;coef[r,:len(c)]=c
                steer.set(idx if width else None,coef if width else None)
                inp=tok(prompts,return_tensors='pt',padding=True).to(device)
                with torch.inference_mode():
                    gen=model.generate(**inp,max_new_tokens=args.max_new_tokens,do_sample=False,repetition_penalty=args.repetition_penalty,
                        stop_strings=['\n'],tokenizer=tok,pad_token_id=tok.pad_token_id)
                stat=steer.stats()
                for r,i in enumerate(batch):
                    text=tok.decode(gen[r,inp['input_ids'].shape[1]:],skip_special_tokens=True).split('\n')[0].strip()
                    rec={'protocol_sha256':protocol,'unit_name':args.unit,'id':ds.ids[i],'condition':cond,'alpha':alpha,'split':args.split,'emotion':ds.y[i],'intensity':float(ds.intensity[i]),'predicted_emotion':predicted[ds.ids[i]],
                         'seeker':msgs[r],'response':text,'features':[int(j) for j in feats[r][0]],'coefficients':[float(c) for c in feats[r][1]],
                         'steer_delta_norm':None if stat is None else stat[0][r],'steer_abs_dz':None if stat is None else stat[1][r],
                         'prompt_sha1':hashlib.sha1(prompts[r].encode()).hexdigest()[:12]}
                    fh.write(json.dumps(rec)+'\n')
                fh.flush();os.fsync(fh.fileno())
            print(f'{args.split} {cond} alpha={alpha} done ({time.perf_counter()-start:.0f}s)',flush=True)
    steer.remove()
    completed=unique_records(gen_path,lambda r:(r['condition'],r['alpha'],r['id']),protocol)
    if {(r['condition'],r['alpha'],r['id']) for r in completed}!=expected:raise RuntimeError('Generation coverage incomplete')
    print('Saved',gen_path)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--n',type=int,help='conversations (default 20 validation pilot / 100 test)')
    p.add_argument('--conditions',nargs='+',default=['none','prompt_gt','category_oracle','category_predicted','intensity','combined','shuffled_label','random'])
    p.add_argument('--alphas',nargs='+',type=float,default=[-2.,-1.,1.,2.],help='validation sweep in training SD units (0 = none)')
    p.add_argument('--layer',type=int);p.add_argument('--unit',choices=['sd','active_mean'],default='sd',help='alpha units: protocol SD, or mean activation when active (larger)');p.add_argument('--random-sets',type=int,default=5);p.add_argument('--shots',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--max-new-tokens',type=int,default=80);p.add_argument('--repetition-penalty',type=float,default=1.1)
    p.add_argument('--seed',type=int,default=42)
    add_model_args(p);a=p.parse_args();a.n=a.n or (20 if a.split=='validation' else 100);main(a)
