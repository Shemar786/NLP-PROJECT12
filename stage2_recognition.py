"""Behavioral recognition under the exact interventions used for response generation.

Scores fixed candidate continuations by summed token log likelihood (no free-text parsing).
Gold labels are used only for training demonstrations and evaluation, never to choose
held-out steering features. Oracle and gold-prompt response conditions are excluded.
"""
import argparse
import json
import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from emotion_common import STAGE2, load_dataset, load_manifest, load_token_stats, write_json
from gemma_sae import add_model_args, resolve_device, load_gemma, load_sae, decoder_layers, Steerer
from stage2_generate import seeker_message
from stage2_protocol import digest, file_digest, lock_config, read_jsonl, unique, paired_mean


def demonstrations(ds, task, seed):
    rng=np.random.default_rng(seed)
    rows=rng.permutation(np.where((ds.split=='train') & np.isfinite(ds.intensity))[0])
    values=ds.labels if task=='category' else list(range(1,6))
    shots=[]
    for value in values:
        matches=[i for i in rows if (ds.y[i] if task=='category' else int(ds.intensity[i]))==value]
        if matches:
            i=matches[0];shots.append({'id':str(ds.ids[i]),'message':seeker_message(ds,i),'answer':str(value)})
    return shots


def prompt(message, task, candidates, shots):
    instruction=('Identify the primary emotion expressed by the person.' if task=='category' else
                 'Estimate the person\'s initial emotional intensity from 1 (lowest) to 5 (highest).')
    return (instruction+' Choose one of: '+', '.join(candidates)+'.\n\n'+
            ''.join(f"Message: {s['message']}\nAnswer: {s['answer']}\n\n" for s in shots)+
            f'Message: {message}\nAnswer:')


def candidate_score(tok, model, device, text, candidate):
    # Incremental decoding preserves the intervention in the KV cache at each step.
    inputs=tok(text,return_tensors='pt').to(device)
    target=tok(' '+candidate,add_special_tokens=False)['input_ids']
    if not target:raise ValueError('Empty candidate tokenization')
    total=0.
    with torch.inference_mode():
        out=model(**inputs,use_cache=True)
        for k,token in enumerate(target):
            total+=float(out.logits[0,-1].float().log_softmax(-1)[token])
            if k+1<len(target):
                out=model(input_ids=torch.tensor([[token]],device=device),past_key_values=out.past_key_values,use_cache=True)
    return total


def metrics(rows, labels):
    gold=[r['emotion'] for r in rows];pred=[r['category_prediction'] for r in rows]
    actual=np.array([r['intensity'] for r in rows]);estimate=np.array([r['intensity_prediction'] for r in rows])
    den=actual.var()+estimate.var()+(actual.mean()-estimate.mean())**2
    return {'n':len(rows),'macro_f1':float(f1_score(gold,pred,labels=labels,average='macro',zero_division=0)),
            'uar':float(recall_score(gold,pred,labels=labels,average='macro',zero_division=0)),
            'accuracy':float(np.mean(np.array(gold)==pred)),
            'intensity_mae':float(np.abs(actual-estimate).mean()),
            'intensity_ccc':float(2*np.mean((actual-actual.mean())*(estimate-estimate.mean()))/den) if den else None}


def summarize(folder, labels, bootstrap, seed):
    rows=read_jsonl(folder/'recognition.jsonl');unique(rows)
    expected={key for key in unique(read_jsonl(folder/'generations.jsonl')) if key[0] not in ('prompt_gt','category_oracle')}
    if set(unique(rows))!=expected:raise ValueError('Finish recognition for every generation before scoring')
    groups={}

    for r in rows:groups.setdefault((r['condition'],r['alpha']),[]).append(r)
    base={r['id']:r for r in groups[('none',0.)]};table=[]
    rng=np.random.default_rng(seed)
    for (cond,alpha),group in sorted(groups.items()):
        group=sorted(group,key=lambda r:r['id'])
        if set(r['id'] for r in group)!=set(base):raise ValueError('Recognition is incomplete or has unpaired IDs')
        m=metrics(group,labels);result={'condition':cond,'alpha':alpha,**m}
        if cond!='none':
            baseline=[base[r['id']] for r in group]
            result['accuracy_vs_none']=paired_mean([int(r['category_prediction']==r['emotion'])-int(b['category_prediction']==b['emotion']) for r,b in zip(group,baseline)],bootstrap,seed)
            result['mae_vs_none']=paired_mean([abs(r['intensity_prediction']-r['intensity'])-abs(b['intensity_prediction']-b['intensity']) for r,b in zip(group,baseline)],bootstrap,seed)
            # Nonlinear metric: resample paired predictions, retaining all seven labels.
            diffs=[]
            for _ in range(bootstrap):
                ix=rng.integers(0,len(group),len(group))
                a=[group[i] for i in ix];b=[baseline[i] for i in ix]
                diffs.append(metrics(a,labels)['macro_f1']-metrics(b,labels)['macro_f1'])
            observed=m['macro_f1']-metrics(baseline,labels)['macro_f1']
            result['macro_f1_vs_none']={'difference':observed,'ci95':np.percentile(diffs,[2.5,97.5]).tolist()}
            if folder.name=='test' and cond=='category_predicted':
                exceed=0
                for _ in range(bootstrap):
                    swap=rng.integers(0,2,len(group))
                    left=[baseline[i] if swap[i] else group[i] for i in range(len(group))]
                    right=[group[i] if swap[i] else baseline[i] for i in range(len(group))]
                    null=metrics(left,labels)['macro_f1']-metrics(right,labels)['macro_f1']
                    exceed+=abs(null)>=abs(observed)-1e-12
                result['macro_f1_vs_none']['p_permutation']=(exceed+1)/(bootstrap+1)

        table.append(result)
    write_json(folder/'recognition_summary.json',{'generation_sha256':file_digest(folder/'generations.jsonl'),'table':table,'note':'Category is primary; ESConv intensity is exploratory. Recognition changes do not establish causal mediation.'})
    return table


def main(args):
    folder=STAGE2/args.split
    manifest=load_manifest('esconv');ds=load_dataset('esconv',manifest['split_seed'])
    if not args.score_only:
        config=json.loads((folder/'generation_config.json').read_text())
        protocol=json.loads((folder/'protocol.json').read_text())
        if config.get('contract')!=protocol['contract']:raise ValueError('Generation protocol mismatch')
        gens=read_jsonl(folder/'generations.jsonl');unique(gens)
        expected={(c,a,i) for c,a in protocol['plan'] for i in protocol['sample']['ids']}
        if set(unique(gens))!=expected:raise ValueError('Finish all response generations before recognition')
        gens=[g for g in gens if g['condition'] not in ('prompt_gt','category_oracle')]
        shots={task:demonstrations(ds,task,args.seed) for task in ['category','intensity']}
        contract={'version':1,'generation_sha256':file_digest(folder/'generations.jsonl'),'shots':shots,
                  'scoring':'sum candidate token log likelihood; prefix space; no EOS','seed':args.seed,
                  'model':config['model'],'sae':config['sae'],'generation_contract':config['contract']}
        lock_config(folder/'recognition_config.json',contract,[folder/'recognition.jsonl'])
        # Force the same model precision and SAE checkpoint as generation.
        args.dtype=config['model']['dtype'];args.target_l0=config['contract']['target_l0']
        args.model_dir=config['contract']['model_dir'];args.sae_dir=config['contract']['sae_dir']
        device=resolve_device(args.device);tok,model,model_info=load_gemma(args,device)
        sae,sae_info=load_sae(config['layer'],args,device)
        if any(model_info[k]!=config['model'][k] for k in ['repo','revision','dtype']) or sae_info!=config['sae']:
            raise ValueError('Model/SAE provenance differs from response generation')
        steer=Steerer(sae,decoder_layers(model)[config['layer']],load_token_stats('esconv',config['layer'])[config['unit_name']])
        path=folder/'recognition.jsonl';done=unique(read_jsonl(path)) if path.exists() else {}
        with path.open('a') as fh:
            for n,g in enumerate(gens):
                if (g['condition'],g['alpha'],g['id']) in done:continue
                if g.get('protocol_sha256')!=digest(config['contract']):raise ValueError('Unversioned generation')
                rec={k:g[k] for k in ['id','condition','alpha','emotion','intensity','seeker']}
                for task in ['category','intensity']:
                    candidates=ds.labels if task=='category' else [str(i) for i in range(1,6)]
                    text=prompt(g['seeker'],task,candidates,shots[task]);scores=[]
                    for candidate in candidates:
                        steer.set([g['features']] if g['features'] else None,[g['coefficients']] if g['features'] else None)
                        scores.append(candidate_score(tok,model,device,text,candidate))
                    probs=np.exp(np.array(scores)-max(scores));probs/=probs.sum()
                    rec[task+'_log_scores']=dict(zip(candidates,scores))
                    rec[task+'_prediction']=candidates[int(np.argmax(scores))] if task=='category' else int(candidates[int(np.argmax(scores))])
                    if task=='category':rec['gold_probability']=float(probs[candidates.index(g['emotion'])])
                fh.write(json.dumps(rec)+'\n');fh.flush()
                print(f"recognition {n+1}/{len(gens)} {g['condition']} alpha={g['alpha']}",flush=True)
        steer.remove()
    summarize(folder,ds.labels,args.bootstrap,args.seed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--score-only',action='store_true');p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42);add_model_args(p)
    main(p.parse_args())
