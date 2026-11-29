"""Reuse-first completion of the corrected history-based Stage 2 protocol.

No full experiment is run by default. audit/prepare/aggregate are CPU-only;
generate/judge/metrics explicitly execute only missing work. Old outputs stay immutable.
"""
import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sklearn.metrics import f1_score
from emotion_common import (ROOT, aligned, load_manifest, load_features, dense, stage1_dir,
                            intensity_ranking, category_ranking, fit_intensity, write_json, load_token_stats)
from stage2_protocol import digest, file_digest, lock_config, read_jsonl, paired_mean
from stage2_study import (HEADERS, SCORES, RUBRIC, PAIR_RETRY_SUFFIXES, parse_pair_choices,
                          valid_rating, merge_features, model_options, csv_save)
from stage2_fast import Journal

CONDITIONS = {'esconv': ['none','random_0','category','category_oracle'],
              'emotwics': ['none','random_0','category','category_oracle','intensity','intensity_oracle','joint','joint_oracle']}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return read_jsonl(path) if path.exists() else []


def outdir(args):
    return args.root / args.dataset


def text(turn):
    return ' '.join(t['text'].strip() for t in turn['tweets']).strip()


def target_task(dataset, record, raw):
    """Return dialogue prefix and immediate next full supporter/operator response."""
    if dataset == 'esconv':
        conversation = raw[int(record['id'])]
        turns = conversation['dialog']
        target = next((i for i,t in enumerate(turns) if t['speaker']=='supporter'), None)
        if target is None:
            return None
        prefix = ['Situation: '+conversation['situation'].strip()]
        prefix.extend(('Seeker' if t['speaker']=='seeker' else 'Supporter')+': '+t['content'].strip() for t in turns[:target])
        end = target
        while end < len(turns) and turns[end]['speaker']=='supporter':
            end += 1
        reference = ' '.join(t['content'].strip() for t in turns[target:end])
        strategies = sorted({t.get('annotation',{}).get('strategy') for t in turns[target:end]
                             if t.get('annotation',{}).get('strategy')})
        # The legacy ESConv input already contains the situation and every opening
        # seeker turn, i.e. the complete history before the first supporter reply.
        opening=' '.join(t['content'] for t in turns[:target]).strip()
        expected=conversation['situation'].strip()+'\n'+opening
        if record['context'] != expected:
            raise ValueError('ESConv history differs from audited legacy opening input')
        context = record['context']
        prompt = HEADERS[dataset]+'Seeker: '+context+'\nSupporter:'
        target_index = target
    else:
        ident, turn = record['id'].rsplit(':',1)
        conversation = raw[str(ident)]
        turns = conversation['turns']
        current = int(turn)
        if not turns[current]['is_made_by_customer']:
            raise ValueError('Expected a customer target context')
        target = current+1
        if target >= len(turns) or turns[target]['is_made_by_customer']:
            return None
        end = target
        while end < len(turns) and not turns[end]['is_made_by_customer']:
            end += 1
        context = '\n'.join(('Customer' if t['is_made_by_customer'] else 'Operator')+': '+text(t) for t in turns[:target])
        reference = ' '.join(text(t) for t in turns[target:end])
        strategies = sorted({s for t in turns[target:end] for s in t.get('response_strats',[])})
        prompt = HEADERS[dataset]+context+'\nOperator:'
        if current==0:
            # Preserve the existing first-turn prompt and judge input verbatim.
            if record['context']!=text(turns[0]):raise ValueError('Customer text provenance mismatch')
            context=record['context']
        target_index = target
    if not reference.strip():
        return None
    return {**record, 'context': context, 'prompt': prompt, 'reference': reference,
            'reference_strategies': strategies, 'target_turn': target_index,
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}


def raw_data(dataset):
    path = ROOT/('data/ESConv.json' if dataset=='esconv' else 'data/emotwics/full_dataset/emotwics_full_corpus.json')
    corpus = read(path)
    return (corpus if dataset=='esconv' else {str(c['id']):c for c in corpus}), path


def make_tasks(args):
    from stage2_study import inputs
    ds, records = inputs(args)
    by_id = {r['id']:r for r in records}
    raw, path = raw_data(args.dataset)
    tasks, excluded = {}, []
    for split in ['validation','test']:
        protocol = read(args.source/args.dataset/split/'protocol.json')
        selected = protocol['ids'][:args.limit or None]
        tasks[split] = []
        for ident in selected:
            if by_id[ident]['split']!=split:raise ValueError('Sample ID belongs to a different dataset split')
            task = target_task(args.dataset,by_id[ident],raw)
            if task:
                tasks[split].append(task)
            else:
                excluded.append({'id':ident,'split':split,'reason':'No immediate next operator/supporter reference'})
        if len({t['conversation_id'] for t in tasks[split]})!=len(tasks[split]):
            raise ValueError('Expected one sampled task per conversation for paired bootstrap')
    return ds, records, tasks, excluded, path


def effective(features, coefficients):
    return [(f,c) for f,c in zip(*merge_features(features,coefficients)) if c != 0.]


def response_signature(prompt, features, coefficients):
    return digest([prompt,effective(features,coefficients)])


def legacy_cache(args):
    """Return compatible generation candidates, with auditable source filenames."""
    from stage2_study import response_prompt
    cache = {}
    for split in ['validation','test']:
        folder = args.source/args.dataset/split
        for row in rows(folder/'generations.jsonl'):
            prompt = response_prompt(args.dataset,row,row['condition'])
            if hashlib.sha256(prompt.encode()).hexdigest() != row.get('prompt_sha256'):
                continue
            signature = response_signature(prompt,row['features'],row['coefficients'])
            cache.setdefault(signature, {**row,'source':str(folder/'generations.jsonl')})
    return cache


def audit(args):
    result = []
    for dataset in ['esconv','emotwics']:
        a = SimpleNamespace(**vars(args)); a.dataset=dataset
        _, _, tasks, excluded, _ = make_tasks(a)
        old = args.source/dataset
        for split in ['validation','test']:
            for artifact in ['generations','judgments','preferences','recognition']:
                path=old/split/(artifact+'.jsonl'); saved=rows(path)
                for condition in sorted({r['condition'] for r in saved}):
                    group=[r for r in saved if r['condition']==condition]
                    result.append({'experiment':split+'/'+artifact,'dataset':dataset,'condition':condition,
                        'status':'Completed' if all(r.get('parsed',True) for r in group) else 'Partial',
                        'source':str(path),'n':len(group),'required_action':'Reuse as legacy results; import only exact prompt/intervention matches into corrected protocol'})
        legacy=legacy_cache(a)
        for split,ts in tasks.items():
            matches=sum(response_signature(t['prompt'],[],[]) in legacy for t in ts)
            result.append({'experiment':split+'/history_protocol','dataset':dataset,'condition':'all required conditions',
                'status':'Partial' if matches else 'Missing','source':str(args.root/dataset/split),
                'n':len(ts),'required_action':f'{matches} exact vanilla prompt matches reusable; other histories require new inference; {len(excluded)} excluded total without next reference'})
        for split, selected in tasks.items():
            corrected=args.root/dataset/split
            prep_path=args.root/dataset/'preparation.json'
            grid=read(prep_path)['alphas'] if prep_path.exists() else args.alphas
            for artifact in ['generations','judgments','preferences','reference_metrics']:
                saved=rows(corrected/(artifact+'.jsonl'))
                for condition in CONDITIONS[dataset]:
                    if artifact=='preferences' and condition=='none':continue
                    if artifact=='reference_metrics' and split=='validation':continue
                    expected=len(selected)*(len(grid) if split=='validation' and condition!='none' else 1)
                    actual=sum(r['condition']==condition and r.get('parsed',True) for r in saved)
                    state='Completed' if actual==expected and expected>0 else 'Partial' if actual else 'Missing'
                    result.append({'experiment':'corrected/'+split+'/'+artifact,'dataset':dataset,'condition':condition,
                        'status':state,'source':str(corrected/(artifact+'.jsonl')),'n':actual,
                        'required_action':'Reuse' if state=='Completed' else f'Complete missing keys only ({actual}/{expected}); compatible legacy outputs imported first'})
        cap=old/'capability'; config=read(cap/'config.json') if (cap/'config.json').exists() else {}
        records=rows(cap/'records.jsonl')
        for p in config.get('profiles',[]):
            group=[r for r in records if r['profile']==p['profile']]
            counts=Counter(r['task'] for r in group)
            result.append({'experiment':'capability','dataset':dataset,'condition':p['profile'],
                'status':'Completed' if counts.get('arc_easy',0)==config.get('benchmarks',{}).get('arc_easy',{}).get('full_rows',-1) and counts.get('hellaswag',0)==config.get('benchmarks',{}).get('hellaswag',{}).get('full_rows',-1) and {r['id'] for r in group if r['task']=='wikitext2'}=={r['id'] for r in records if r['profile']=='none' and r['task']=='wikitext2'} and counts.get('wikitext2',0)>0 else 'Partial',
                'source':str(cap/'records.jsonl'),'n':len(group),'required_action':f'Reuse saved benchmark predictions; counts={dict(counts)}; new intensity routing is a different intervention'})
        for metric in ['bertscore_f1','rougeL','strategy_macro_f1','oracle_SAE_steering','predicted_arousal_routing']:
            current=args.root/dataset/'test'
            if metric in ['oracle_SAE_steering','predicted_arousal_routing']:
                completed=rows(current/'generations.jsonl')
                completed=[r for r in completed if r['condition'].endswith('_oracle')] if metric=='oracle_SAE_steering' else [r for r in completed if r['condition'] in ['intensity','joint']]
            else:
                completed=rows(current/'reference_metrics.jsonl')
            status='Partial' if completed else 'Missing'
            summary=current/'evaluation_summary.json'
            if summary.exists() and completed:status='Completed' if all(r.get('status')=='Completed' for r in read(summary).get('table',[])) else 'Partial'
            if metric=='predicted_arousal_routing' and dataset=='esconv':continue
            result.append({'experiment':'corrected_evaluation','dataset':dataset,'condition':metric,'status':status,
                'source':str(current),'n':len(completed),'required_action':'Reuse completed outputs; evaluate or infer only missing keys'})
    args.root.mkdir(parents=True,exist_ok=True)
    csv_save(args.root/'completion_status.csv',result)
    write_json(args.root/'completion_status.json',result)
    print(args.root/'completion_status.csv')


def prepare(args):
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ds, records, tasks, excluded, raw_path=make_tasks(args)
    output=outdir(args)
    source=args.source/args.dataset
    sets = read(source/'strict_sets.json')
    if args.feature_pooling == 'sae_frequency':
        from stage2_study import strict_sets, csv_rows
        discovery = stage1_dir(args.dataset)/'features_layer17_frequency'
        summary = read(discovery/'summary.json')
        if (summary['dataset'], summary['layer'], summary['pooling']) != (args.dataset, 17, args.feature_pooling):
            raise ValueError('Frequency discovery metadata does not match dataset and layer')
        intensity_k = args.intensity_top_k or sets['k']
        category_k = args.category_top_k or sets['k']
        sets = strict_sets(csv_rows(discovery/'category_features.csv'),
                           csv_rows(discovery/'intensity_features.csv'), summary['thresholds'],
                           max(category_k, intensity_k))
        sets['category'] = {label: sets['category'].get(label, [])[:category_k]
                            for label in ds.labels}
        sets['intensity'] = sets['intensity'][:intensity_k]
        sets['intensity_sign'] = sets['intensity_sign'][:intensity_k]
        sets.update(dataset=args.dataset, layer=17, pooling=args.feature_pooling,
                    k=intensity_k, category_top_k=category_k, strict=True,
                    category_counts={label: len(ids) for label, ids in sets['category'].items()})
        print('Strict category factors per label:', sets['category_counts'], flush=True)
        if args.dataset == 'esconv':
            sets.update(intensity=[], intensity_sign=[])
        elif not sets['intensity']:
            raise ValueError('No strict intensity factors were found by frequency discovery for EmoTwiCS')
        else:
            print(f"Strict arousal factors: {len(sets['intensity'])}/{intensity_k} (cap)", flush=True)
    elif args.category_top_k is not None or args.intensity_top_k is not None:
        # The saved max lists are already ranked. Subsetting preserves eligibility and order.
        category_k = args.category_top_k or sets['k']
        intensity_k = args.intensity_top_k or sets['k']
        if max(category_k, intensity_k) > sets['k']:
            from stage2_study import strict_sets, csv_rows
            discovery = stage1_dir(args.dataset)/'features_layer17'
            summary = read(discovery/'summary.json')
            if (summary['dataset'], summary['layer'], summary['pooling']) != (args.dataset, 17, 'sae_max'):
                raise ValueError('Max discovery metadata does not match the requested dataset and layer')
            ranked = strict_sets(csv_rows(discovery/'category_features.csv'),
                                 csv_rows(discovery/'intensity_features.csv'),
                                 summary['thresholds'], max(category_k, intensity_k))
            old_k = sets['k']
            if (any(ranked['category'].get(label, [])[:old_k] != factors
                    for label, factors in sets['category'].items())
                    or any(ranked[key][:old_k] != sets[key] for key in ('intensity', 'intensity_sign'))):
                raise ValueError('Expanded ranks do not match the saved steering lists')
            sets['category'] = ranked['category']
            if args.dataset == 'emotwics':
                for key in ('intensity', 'intensity_sign'):
                    sets[key] = ranked[key]
        sets['category'] = {label: factors[:category_k] for label, factors in sets['category'].items()}
        sets['intensity'] = sets['intensity'][:intensity_k]
        sets['intensity_sign'] = sets['intensity_sign'][:intensity_k]
        sets.update(k=intensity_k, category_top_k=category_k,
                    category_counts={label: len(sets['category'].get(label, [])) for label in ds.labels})
    if sets['layer'] != 17 or sets['pooling'] != args.feature_pooling:
        raise ValueError('Strict features must match layer 17 and the requested discovery pooling')
    options=read(source/'validation/protocol.json')['contract']['options']
    contract={'version':2,'dataset':args.dataset,'sets':digest(sets),'raw_sha256':file_digest(raw_path),
        'split_ids':{s:[t['id'] for t in ts] for s,ts in tasks.items()},'options':options,
        'seed':args.seed,'max_new_tokens':80,'alphas':args.alphas,'conditions':CONDITIONS[args.dataset],
        'routing':'category=predicted or gold label union; intensity=sign(within_r)*clip((arousal-3)/2,-1,1); shared contributions summed',
        'source_protocol':file_digest(source/'validation/protocol.json')}
    lock_config(output/'preparation.json',contract,[output/'tasks.json'])
    write_json(output/'strict_sets.json',sets)
    write_json(output/'tasks.json',tasks)
    write_json(output/'excluded_tasks.json',excluded)
    predictions_path=output/'predictions.json'
    if predictions_path.exists():
        print('Reusing cached routing predictions:',predictions_path);return
    # Category predictions already exist for every originally sampled item. No probe rerun.
    cache={r['id']:r['predicted_emotion'] for s in ['validation','test'] for r in rows(source/s/'generations.jsonl')}
    predictions={t['id']:{'category':cache[t['id']], 'arousal':None} for ts in tasks.values() for t in ts}
    if args.dataset=='emotwics':
        X=load_features(args.dataset,17,'sae_max'); train, validation, _=ds.split_indices()
        ranking=intensity_ranking(ds,X,train)
        columns=np.argsort(-ranking,kind='stable')[:128]; columns=columns[np.isfinite(ranking[columns])]
        A=dense(X,columns); best=None
        train=train[np.isfinite(ds.intensity[train])];validation=validation[np.isfinite(ds.intensity[validation])]
        for penalty in [1.,10.,100.,1000.]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=penalty)).fit(A[train],ds.intensity[train])
            pred=np.clip(model.predict(A[validation]),1,5)
            mae=float(np.abs(pred-ds.intensity[validation]).mean())
            if best is None or mae<best[0]:best=mae,penalty,model
        pos={str(ident):i for i,ident in enumerate(ds.ids)}
        for ident in predictions:
            predictions[ident]['arousal']=float(np.clip(best[2].predict(A[[pos[ident]]])[0],1,5))
        joblib.dump(best[2],output/'intensity_probe.joblib')
        write_json(output/'intensity_probe_config.json',{'train_ids':ds.ids[train].tolist(),
            'validation_mae':best[0],'ridge_alpha':best[1],'columns':columns.tolist(),
            'feature_ranking':'training category-adjusted intensity correlation','test_labels_used':False})
    write_json(predictions_path,predictions)
    print('Prepared history tasks:',{s:len(ts) for s,ts in tasks.items()},'excluded',len(excluded))


def intervention(sets, row, prediction, condition, alpha):
    oracle=condition.endswith('_oracle')
    labels=row['emotion'] if oracle else prediction['category']
    cats=sorted({f for label in labels for f in sets['category'].get(label,[])})
    intensity=row['intensity'] if oracle else prediction.get('arousal')
    scale=0. if intensity is None else float(np.clip((intensity-3.)/2.,-1,1))
    if condition.startswith('category'):
        return cats,[alpha]*len(cats)
    intensity_coefficients=[alpha*scale*sign for sign in sets['intensity_sign']]
    if condition.startswith('intensity'):
        return sets['intensity'],intensity_coefficients
    if condition.startswith('joint'):
        return merge_features(cats+sets['intensity'],[alpha]*len(cats)+intensity_coefficients)
    return [],[]


def generate(args):
    import torch
    from tqdm.auto import tqdm
    from gemma_sae import Steerer,decoder_layers
    from stage2_generate import RandomMatcher
    output=outdir(args); contract=read(output/'preparation.json')
    if args.seed!=contract['seed'] or args.alphas!=contract['alphas']:
        raise ValueError('Use the prepared seed and alpha grid; changed settings need a new corrected root')
    tasks=read(output/'tasks.json')[args.split]; predictions=read(output/'predictions.json')
    sets=read(output/'strict_sets.json')
    for k,v in contract['options'].items():setattr(args,k,v)
    if args.split=='test':
        frozen=read(output/'frozen.json')
        if frozen['contract']!=contract:raise ValueError('Frozen protocol mismatch')
        for name,sha in frozen['validation_files'].items():
            if file_digest(output/'validation'/name)!=sha:raise ValueError('Validation changed since freeze')
        plan=[(c,frozen['alpha'][c]) for c in CONDITIONS[args.dataset]]
    else:
        plan=[(c,a) for c in CONDITIONS[args.dataset] for a in ([0.] if c=='none' else contract['alphas'])]
    folder=output/args.split
    protocol={'contract':contract,'ids':[t['id'] for t in tasks],'plan':plan}
    lock_config(folder/'protocol.json',protocol,[folder/'generations.jsonl'])
    journal=Journal(folder/'generations.jsonl')
    expected={f'{c}|{a}|{t["id"]}' for c,a in plan for t in tasks}
    if not set(journal.records)<=expected:raise ValueError('Unexpected generation keys')
    if set(journal.records)==expected:
        print('Generation complete: reused without loading model');return
    device,tok,model,sae,info,sae_info=model_options(args)
    legacy_model=read(args.source/args.dataset/'validation/model.json')
    if any(info[k]!=legacy_model['model'][k] for k in ['repo','revision','dtype']) or sae_info!=legacy_model['sae']:
        raise ValueError('Model/SAE differs from compatible legacy generation')
    lock_config(folder/'model.json',{'model':info,'sae':sae_info},[folder/'generations.jsonl'])
    stats=load_token_stats(args.dataset,17)
    steer=Steerer(sae,decoder_layers(model)[17],stats['sd']);steer.track_stats=False
    norms=sae.p['W_dec'].norm(dim=1).cpu().numpy()
    all_real=set(sets['intensity']).union(*(set(v) for v in sets['category'].values()))
    matcher=RandomMatcher(stats,norms,all_real,stats['sd'])
    cache=legacy_cache(args)
    for row in journal.records.values():cache[response_signature(row['prompt'],row['features'],row['coefficients'])]=row
    def save(task,c,a,f,coef,response,origin):
        record={**task,'dataset':args.dataset,'condition':c,'alpha':a,'features':f,'coefficients':coef,
            'response':response,'predicted_emotion':predictions[task['id']]['category'],
            'predicted_arousal':predictions[task['id']]['arousal'],'protocol_sha256':digest(contract),
            'origin':origin,'key':f'{c}|{a}|{task["id"]}'}
        journal.add(record)
        cache[response_signature(task['prompt'],f,coef)]=record
    tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    started=time.perf_counter()
    try:
        for c,a in plan:
            todo=[]
            for task in tasks:
                if f'{c}|{a}|{task["id"]}' in journal.records:continue
                f,coef=intervention(sets,task,predictions[task['id']],c,a)
                if c=='random_0':
                    target='joint' if args.dataset=='emotwics' else 'category'
                    real,cs=intervention(sets,task,predictions[task['id']],target,a)
                    seed=int(hashlib.sha256((task['id']+str(args.seed)).encode()).hexdigest()[:8],16)
                    f=matcher.sets(real,1,seed)[0][0] if real else []
                    numerator=np.linalg.norm(np.array(cs)*stats['sd'][real]*norms[real])
                    denominator=np.linalg.norm(np.array(cs)*stats['sd'][f]*norms[f])
                    coef=[float(v*(numerator/denominator if denominator>0 else 1.)) for v in cs]
                signature=response_signature(task['prompt'],f,coef)
                if signature in cache:
                    candidate=cache[signature]
                    save(task,c,a,f,coef,candidate['response'],{'method':'reused_exact_prompt_intervention',
                        'source':candidate.get('source',str(folder/'generations.jsonl'))})
                else:todo.append((task,f,coef))
            for b in tqdm(range(0,len(todo),args.batch_size),desc=f'{args.dataset} {args.split} {c} {a}'):
                batch=todo[b:b+args.batch_size]
                # Greedy zero interventions share a response for identical prompts across conditions.
                width=max([len(f) for _,f,_ in batch]+[0]);idx=np.full((len(batch),width),-1);cs=np.zeros((len(batch),width))
                for i,(_,f,co) in enumerate(batch):idx[i,:len(f)]=f;cs[i,:len(co)]=co
                steer.set(idx if width else None,cs if width else None)
                inp=tok([t['prompt'] for t,_,_ in batch],return_tensors='pt',padding=True).to(device)
                if inp.input_ids.shape[1]+80>model.config.max_position_embeddings:
                    raise ValueError('History exceeds model context; no silent truncation is permitted')
                with torch.inference_mode():
                    result=model.generate(**inp,max_new_tokens=80,do_sample=False,repetition_penalty=1.1,
                        stop_strings=['\n'],tokenizer=tok,pad_token_id=tok.pad_token_id)
                for i,(task,f,co) in enumerate(batch):
                    response=tok.decode(result[i,inp.input_ids.shape[1]:],skip_special_tokens=True).split('\n')[0].strip()
                    save(task,c,a,f,co,response,{'method':'new_batched_inference'})
            print(f'{c} {a}: total saved={len(journal.records)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
    finally:steer.remove()


def point_signature(context,response):
    return digest([context,response,RUBRIC])


def require_stage_inputs(args, phase):
    folder=outdir(args)/args.split
    names=['protocol.json','generations.jsonl']
    if phase=='judge':names.append('../preparation.json')
    missing=[str(folder/name) for name in names if not (folder/name).is_file()]
    if missing:
        raise ValueError(f'{phase} prerequisites missing: '+', '.join(missing)+
            f'. Resume the ordered pipeline: bash scripts/run_stage2_remaining.sh all {args.dataset}. '
            'Validation must finish and freeze before test generation; do not run test-only stages yet.')
    protocol=read(folder/'protocol.json')
    expected={(c,a,i) for c,a in protocol['plan'] for i in protocol['ids']}
    actual=rows(folder/'generations.jsonl')
    keys=[(r['condition'],r['alpha'],r['id']) for r in actual]
    if set(keys)!=expected or len(keys)!=len(expected) or not expected:
        raise ValueError(f'{phase} requires complete {args.split} generation. Resume: '
                         f'bash scripts/run_stage2_remaining.sh all {args.dataset}')


def json_schema_constraint(tokenizer, prefix_length, kinds):
    """Finite JSON grammar: preferences are A/B/TIE; scores are integer 1..5.

    This restricts syntax only. It never interprets A|B or invents a preference.
    """
    from itertools import product
    tries={}
    eos=tokenizer.eos_token_id
    if eos is None:raise ValueError('Constrained judge decoding requires EOS token')
    for kind in set(kinds):
        trie={}
        choices=['A','B','TIE'] if kind=='pair' else list(range(1,6))
        for values in product(choices,repeat=len(SCORES)):
            raw=json.dumps(dict(zip(SCORES,values)),separators=(',',':'))
            node=trie
            for token in tokenizer(raw,add_special_tokens=False)['input_ids']:
                node=node.setdefault(token,{})
            node[eos]={}
        tries[kind]=trie
    def allowed(batch_id, sequence):
        node=tries[kinds[batch_id]]
        for token in sequence[prefix_length:].tolist():
            if token==eos:return [eos]
            if token not in node:raise ValueError('Judge generated a token outside its JSON grammar')
            node=node[token]
        return list(node) or [eos]
    return allowed


def judge(args):
    from tqdm.auto import tqdm
    from stage2_judge import parse,chat
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from gemma_sae import resolve_device
    output=outdir(args);folder=output/args.split
    require_stage_inputs(args,'judge')
    if args.seed!=read(output/'preparation.json')['seed']:raise ValueError('Judge seed differs from prepared protocol')
    generations=list(Journal(folder/'generations.jsonl').records.values())
    protocol=read(folder/'protocol.json')
    expected={(c,a,i) for c,a in protocol['plan'] for i in protocol['ids']}
    if {(g['condition'],g['alpha'],g['id']) for g in generations}!=expected:raise ValueError('Complete generation first')
    # Reuse judge model and rubric from the original run, with stronger fixed output schema.
    old=read(args.source/args.dataset/args.split/'judge_config.json')
    config={'model':old['model'],'revision':old['revision'],'rubric':RUBRIC,'seed':args.seed,
            'generation_sha256':file_digest(folder/'generations.jsonl'),'format':'flat JSON preferences, two schema retries'}
    lock_config(folder/'judge_config.json',config)
    point=Journal(folder/'judgments.jsonl');pairs=Journal(folder/'preferences.jsonl')
    attempts=Journal(folder/'invalid_judge_attempts.jsonl')
    cache={}
    pair_cache={}
    for split in ['validation','test']:
        for row in rows(args.source/args.dataset/split/'judgments.jsonl'):
            if valid_rating(row):cache[point_signature(row['context'],row['response'])]={**row,'rating_source':str(args.source/args.dataset/split/'judgments.jsonl')}
        old_folder=args.source/args.dataset/split
        originals={(g['condition'],g['alpha'],g['id']):g for g in rows(old_folder/'generations.jsonl')}
        source_seed=read(old_folder/'judge_config.json').get('seed',args.seed)
        for p in rows(old_folder/'preferences.jsonl'):
            if not p.get('parsed') or p.get('reference')!='none':continue
            a=originals.get((p['condition'],p['alpha'],p['id']))
            b=originals.get(('none',0.,p['id']))
            if a is None or b is None or a['context']!=b['context']:continue
            signature=digest([a['context'],a['response'],b['response'],RUBRIC])
            source_flip=int(hashlib.sha256((p['key']+str(source_seed)).encode()).hexdigest(),16)%2
            pair_cache[signature]={**p,'rating_source':str(old_folder/'preferences.jsonl'),
                                   'condition_is':'B' if source_flip else 'A'}
    cache.update({point_signature(r['context'],r['response']):r for r in point.records.values()})
    tasks=[]
    queued_points=set()
    for g in generations:
        if g['key'] in point.records:continue
        signature=point_signature(g['context'],g['response'])
        if signature in cache:
            row=cache[signature];point.add({**g,**{s:row[s] for s in SCORES},'parsed':True,'rating_origin':'reused_identical_context_response','rating_source':row.get('rating_source',str(folder/'judgments.jsonl'))})
        elif not g['response']:
            point.add({**g,**dict.fromkeys(SCORES,1),'parsed':True,'rating_origin':'empty_reply'})
        else:
            prompt=f'Evaluate this next reply.\n{RUBRIC}\nContext:\n{g["context"]}\nReply:\n{g["response"]}\nReturn a flat JSON object with integer scores for: '+', '.join(SCORES)
            if signature not in queued_points:
                tasks.append(('point',g['key'],g,prompt));queued_points.add(signature)
    baseline={g['id']:g for g in generations if g['condition']=='none'}
    for g in generations:
        if g['condition']=='none':continue
        b=baseline[g['id']];key=g['key']+'|none'
        if key in pairs.records:continue
        flip=int(hashlib.sha256((key+str(args.seed)).encode()).hexdigest(),16)%2
        a_response,b_response=(b['response'],g['response']) if flip else (g['response'],b['response'])
        meta={'key':key,'id':g['id'],'condition':g['condition'],'reference':'none','alpha':g['alpha'],'condition_is':'B' if flip else 'A'}
        if g['response']==b['response']:
            pairs.add({**meta,**dict.fromkeys(SCORES,'tie'),'parsed':True,'rating_origin':'identical_responses'});continue
        previous=pair_cache.get(digest([g['context'],g['response'],b['response'],RUBRIC]))
        if previous is not None:
            pairs.add({**meta,**{s:previous[s] for s in SCORES},'condition_is':previous['condition_is'],
                'parsed':True,'rating_origin':'reused_identical_context_response_pair',
                'rating_source':previous['rating_source'],'source_pair_key':previous['key']})
            continue
        prompt=f'Compare these next replies.\n{RUBRIC}\nContext:\n{g["context"]}\nReply A:\n{a_response}\nReply B:\n{b_response}\nReturn ONLY flat JSON with each criterion mapped to A, B, or TIE: '+', '.join(SCORES)+PAIR_RETRY_SUFFIXES[0]
        tasks.append(('pair',key,meta,prompt))
    if not tasks:print('All judge results reused; no model load');return
    lock_config(folder/'judge_execution.json',{'model':old['model'],'revision':old['revision'],
        'max_new_tokens':256,'rubric':RUBRIC,'point_format':'four integer values 1-5','pair_format':PAIR_RETRY_SUFFIXES})
    device=resolve_device(args.device)
    tok=AutoTokenizer.from_pretrained(old['model'],revision=old['revision']);tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(old['model'],revision=old['revision'],dtype=torch.bfloat16).to(device).eval()
    lock_config(folder/'judge_repair_config.json',{'version':1,'method':'finite JSON grammar on retries only',
        'pair_values':['A','B','TIE'],'point_values':[1,2,3,4,5],'criteria':SCORES,
        'judge_config_sha256':file_digest(folder/'judge_config.json')})
    pending=tasks
    for attempt in range(3):
        retry=[]
        for i in tqdm(range(0,len(pending),args.judge_batch_size),desc=f'Judge {args.dataset} {args.split}, attempt {attempt+1}'):
            batch=pending[i:i+args.judge_batch_size]
            prompts=[chat(tok,t[3]+ ('\nReturn only the required flat JSON schema, without explanation.'*attempt)) for t in batch]
            inp=tok(prompts,padding=True,return_tensors='pt').to(device)
            constraints={}
            if attempt>0:
                constraints['prefix_allowed_tokens_fn']=json_schema_constraint(tok,inp.input_ids.shape[1],[t[0] for t in batch])
            with torch.inference_mode():
                generated=model.generate(**inp,max_new_tokens=256,do_sample=False,pad_token_id=tok.pad_token_id,**constraints)
            for item,result in zip(batch,generated):
                kind,key,meta,prompt=item
                raw=tok.decode(result[inp.input_ids.shape[1]:],skip_special_tokens=True)
                parsed=parse(raw) if kind=='point' else parse_pair_choices(raw)
                valid=valid_rating(parsed) if kind=='point' else parsed is not None
                if not valid:
                    attempts.add({'key':key+f'|{time.time_ns()}','raw':raw,'attempt':attempt,'kind':kind});retry.append(item);continue
                if kind=='point':
                    for g in generations:
                        if g['key'] not in point.records and point_signature(g['context'],g['response'])==point_signature(meta['context'],meta['response']):
                            point.add({**g,**{s:parsed[s] for s in SCORES},'parsed':True,'raw':raw,'rating_origin':'new_batched_judge_shared_identical_input','format_retry':attempt,
                                'decoding':'json_constrained' if attempt else 'original'})
                else:
                    own=meta['condition_is']
                    pairs.add({**meta,**{s:'tie' if parsed[s]=='TIE' else 'win' if parsed[s]==own else 'loss' for s in SCORES},
                               'parsed':True,'raw':raw,'rating_origin':'new_batched_judge','format_retry':attempt,
                               'decoding':'json_constrained' if attempt else 'original'})
        pending=retry
        if not pending:break
    if pending:raise ValueError(f'{len(pending)} invalid judgments remain; completed outputs retained, rerun judge')


def freeze(args):
    output=outdir(args);folder=output/'validation';contract=read(output/'preparation.json')
    gs=list(Journal(folder/'generations.jsonl').records.values());js=list(Journal(folder/'judgments.jsonl').records.values())
    protocol=read(folder/'protocol.json')
    expected={f'{c}|{a}|{ident}' for c,a in protocol['plan'] for ident in protocol['ids']}
    if {g['key'] for g in gs}!=expected or {g['key'] for g in js}!=expected or not all(valid_rating(r) for r in js):
        raise ValueError('Complete validation generations and quality ratings before freezing')
    groups=defaultdict(list)
    for row in js:groups[(row['condition'],row['alpha'])].append(row)
    alpha={'none':0.}
    for condition in CONDITIONS[args.dataset]:
        if condition in ['none','random_0']:continue
        candidates=[(float(np.mean([[r[s] for s in SCORES] for r in group])),a)
                    for (c,a),group in groups.items() if c==condition]
        if not candidates:raise ValueError('Missing validation condition '+condition)
        alpha[condition]=max(candidates,key=lambda x:(x[0],-abs(x[1]),-x[1]))[1]
    alpha['random_0']=alpha.get('joint',alpha['category'])
    frozen={'contract':contract,'alpha':alpha,'selection':'equal mean four judge criteria; ties minimum absolute alpha; random_0 inherits joint/category alpha',
            'validation_files':{name:file_digest(folder/name) for name in ['protocol.json','generations.jsonl','judgments.jsonl','judge_config.json','model.json']}}
    lock_config(output/'frozen.json',frozen)
    print('Frozen corrected conditions:',alpha)


def strategy_model(args):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.dummy import DummyClassifier
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.preprocessing import MultiLabelBinarizer
    output=outdir(args);path=output/'strategy_classifier.joblib'
    if path.exists():return joblib.load(path)
    ds=aligned(args.dataset,load_manifest(args.dataset));raw,_=raw_data(args.dataset)
    # All response turns in training/validation conversations, never generated or test replies.
    split_of={str(g):str(s) for g,s in zip(ds.groups,ds.split)}
    samples=[]
    corpus=enumerate(raw) if args.dataset=='esconv' else raw.items()
    for cid,c in corpus:
        split=split_of.get(str(cid))
        if split not in ['train','validation']:continue
        for turn in c['dialog' if args.dataset=='esconv' else 'turns']:
            if args.dataset=='esconv':
                if turn['speaker']!='supporter':continue
                labels=[turn.get('annotation',{}).get('strategy')];labels=[l for l in labels if l]
                response=turn['content'].strip()
            else:
                if turn['is_made_by_customer']:continue
                labels=turn.get('response_strats',[]);response=text(turn)
            if labels and response:samples.append((split,response,labels))
    labels=sorted({l for s,t,ls in samples if s=='train' for l in ls})
    binarizer=MultiLabelBinarizer(classes=labels)
    train=[(t,l) for s,t,l in samples if s=='train'];val=[(t,l) for s,t,l in samples if s=='validation']
    Y=binarizer.fit_transform([l for t,l in train]); V=binarizer.transform([l for t,l in val])
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True)
    X=vectorizer.fit_transform([t for t,l in train]);XV=vectorizer.transform([t for t,l in val])
    best=None
    for C in [.1,1.,10.]:
        classifier=OneVsRestClassifier(LogisticRegression(C=C,class_weight='balanced',solver='liblinear',max_iter=1500)).fit(X,Y)
        predicted=classifier.predict(XV);score=float(f1_score(V,predicted,average='macro',zero_division=0))
        if best is None or score>best[0]:best=score,C,classifier
    bundle={'vectorizer':vectorizer,'classifier':best[2],'labels':labels}
    joblib.dump(bundle,path)
    write_json(output/'strategy_classifier_config.json',{'labels':labels,'C':best[1],'validation_macro_f1':best[0],
        'train_response_count':len(train),'validation_response_count':len(val),'threshold':.5,
        'limitation':'Classifier-based strategy alignment proxy, not verified human strategy annotation.'})
    return bundle


def metrics(args):
    require_stage_inputs(args,'metrics')
    output=outdir(args);folder=output/args.split
    existing=list(Journal(folder/'generations.jsonl').records.values())
    completed=Journal(folder/'reference_metrics.jsonl').records
    cfg=folder/'reference_metric_config.json'
    if cfg.exists() and (read(cfg)['generation_sha256']!=file_digest(folder/'generations.jsonl') or read(cfg)['bert_model']!=args.bert_model):
        raise ValueError('Reference metric source/model changed')
    if existing and all(g['key'] in completed for g in existing):
        print('All reference metrics reused; no metric-model load or downloads');return
    from tqdm.auto import tqdm
    from rouge_score import rouge_scorer
    from bert_score import BERTScorer
    from transformers import AutoConfig
    from huggingface_hub import snapshot_download
    from sklearn.preprocessing import MultiLabelBinarizer
    import torch
    output=outdir(args);folder=output/args.split
    generations=list(Journal(folder/'generations.jsonl').records.values())
    config_path=folder/'reference_metric_config.json'
    old=read(config_path) if config_path.exists() else None
    reference_revision=old['bert_revision'] if old else AutoConfig.from_pretrained(args.bert_model)._commit_hash
    from importlib.metadata import version
    config={'libraries':{p:version(p) for p in ['bert-score','rouge-score','scikit-learn']},
            'generation_sha256':file_digest(folder/'generations.jsonl'),'bert_model':args.bert_model,
            'bert_revision':reference_revision,'bert_layers':9,'idf':False,'rescale':False,
            'rouge':'rougeL F1, no English stemming; Unicode word tokenizer',
            'strategy':'train-only classifier, validation-selected C'}
    lock_config(config_path,config,[folder/'reference_metrics.jsonl'])
    journal=Journal(folder/'reference_metrics.jsonl')
    todo=[g for g in generations if g['key'] not in journal.records]
    if not todo:print('All reference metrics reused');return
    bundle=strategy_model(args)
    lock_config(folder/'strategy_provenance.json',{'classifier_sha256':file_digest(output/'strategy_classifier.joblib')})
    # Pin model snapshot explicitly: BERTScorer does not expose a revision argument.
    snapshot=snapshot_download(args.bert_model,revision=reference_revision)
    from gemma_sae import resolve_device
    scorer=BERTScorer(model_type=snapshot,num_layers=9,device=resolve_device(args.device),batch_size=args.metric_batch_size,
                      idf=False,rescale_with_baseline=False)
    class UnicodeTokenizer:
        def tokenize(self,value):return re.findall(r'\w+',value.lower(),flags=re.UNICODE)
    rouge=rouge_scorer.RougeScorer(['rougeL'],tokenizer=UnicodeTokenizer())
    labels=bundle['labels']
    cache={(r['response'],r['reference']):r for r in journal.records.values()}
    for b in tqdm(range(0,len(todo),args.metric_batch_size),desc='Reference metrics'):
        batch=todo[b:b+args.metric_batch_size]
        unknown=list({(g['response'],g['reference']):g for g in batch if (g['response'],g['reference']) not in cache}.values())
        if unknown:
            _,_,f1=scorer.score([g['response'] for g in unknown],[g['reference'] for g in unknown],batch_size=args.metric_batch_size)
            pred=bundle['classifier'].predict(bundle['vectorizer'].transform([g['response'] for g in unknown]))
            for g,f,pr in zip(unknown,f1.tolist(),pred):
                cache[(g['response'],g['reference'])]={'bertscore_f1':float(f),'rougeL':rouge.score(g['reference'],g['response'])['rougeL'].fmeasure,
                    'strategy_prediction':[label for label,value in zip(labels,pr) if value]}
        for g in batch:
            values=cache[(g['response'],g['reference'])]
            journal.add({**{k:g[k] for k in ['key','id','conversation_id','condition','alpha','response','reference','reference_strategies']},
                **{k:values[k] for k in ['bertscore_f1','rougeL','strategy_prediction']},'origin':'evaluated_saved_response'})


def aggregate(args):
    require_stage_inputs(args,'aggregate')
    output=outdir(args);folder=output/args.split
    gs=list(Journal(folder/'generations.jsonl').records.values())
    js=list(Journal(folder/'judgments.jsonl').records.values())
    ms=list(Journal(folder/'reference_metrics.jsonl').records.values())
    ps=list(Journal(folder/'preferences.jsonl').records.values())
    by_key={r['key']:r for r in gs};base={r['id']:r for r in gs if r['condition']=='none'}
    quality={r['key']:r for r in js};reference={r['key']:r for r in ms}
    table=[];cases=[]
    for condition,alpha in sorted({(r['condition'],r['alpha']) for r in gs}):
        group=[r for r in gs if r['condition']==condition and r['alpha']==alpha]
        bands=['all','low','medium','high'] if args.dataset=='emotwics' else ['all']
        for band in bands:
            selected=[r for r in group if band=='all' or ('low' if r['intensity']<=2 else 'medium' if r['intensity']==3 else 'high')==band]
            if not selected:continue
            for metric in SCORES+['bertscore_f1','rougeL']:
                source=quality if metric in SCORES else reference
                matched=[r for r in selected if r['key'] in source and base[r['id']]['key'] in source]
                if len(matched)!=len(selected):
                    table.append({'condition':condition,'alpha':alpha,'band':band,'metric':metric,'status':'Partial',
                        'n':len(matched),'expected_n':len(selected)});continue
                a=[source[r['key']][metric] for r in matched];b=[source[base[r['id']]['key']][metric] for r in matched]
                absolute=paired_mean(a,args.bootstrap,args.seed);delta=paired_mean(np.array(a)-b,args.bootstrap,args.seed)
                table.append({'condition':condition,'alpha':alpha,'band':band,'metric':metric,'status':'Completed','n':len(a),
                    'mean':absolute['difference'],'ci95':absolute['ci95'],'delta_vs_none':delta['difference'],'delta_ci95':delta['ci95']})
            # Nonlinear multilabel strategy Macro-F1 uses complete train label set.
            matched=[r for r in selected if r['key'] in reference and base[r['id']]['key'] in reference]
            classifier=output/'strategy_classifier_config.json'
            if len(matched)==len(selected) and classifier.exists():
                labels=read(classifier)['labels']
                def strategy_score(items):
                    gold=[[int(l in r['reference_strategies']) for l in labels] for r in items]
                    prediction=[[int(l in reference[r['key']]['strategy_prediction']) for l in labels] for r in items]
                    return float(f1_score(gold,prediction,average='macro',zero_division=0))
                controls=[base[r['id']] for r in matched]
                rng=np.random.default_rng(args.seed);estimates=[];deltas=[]
                for _ in range(args.bootstrap):
                    ix=rng.integers(len(matched),size=len(matched));a=strategy_score([matched[i] for i in ix]);b=strategy_score([controls[i] for i in ix])
                    estimates.append(a);deltas.append(a-b)
                value=strategy_score(matched)
                table.append({'condition':condition,'alpha':alpha,'band':band,'metric':'strategy_macro_f1','status':'Completed',
                    'n':len(matched),'mean':value,'ci95':np.percentile(estimates,[2.5,97.5]).tolist(),
                    'delta_vs_none':value-strategy_score(controls),'delta_ci95':np.percentile(deltas,[2.5,97.5]).tolist()})
    pair_table=[]
    for condition,alpha in sorted({(p['condition'],p['alpha']) for p in ps}):
        group=[p for p in ps if p['condition']==condition and p['alpha']==alpha]
        for score in SCORES:
            counts=Counter(p[score] for p in group)
            preference=paired_mean([{'win':1.,'tie':.5,'loss':0.}[p[score]] for p in group],args.bootstrap,args.seed)
            pair_table.append({'condition':condition,'alpha':alpha,'metric':score,'n':len(group),
                **{v:counts[v]/len(group) for v in ['win','tie','loss']},'preference':preference['difference'],'ci95':preference['ci95']})
    for g in gs:
        b=base[g['id']]
        if g['condition']=='none' or g['key'] not in quality or b['key'] not in quality:continue
        cases.append({'id':g['id'],'condition':g['condition'],'emotion':g['emotion'],'arousal':g['intensity'],
            'context':g['context'],'reference':g['reference'],'vanilla':b['response'],'response':g['response'],
            **{s+'_delta':quality[g['key']][s]-quality[b['key']][s] for s in SCORES},'manual_review_required':True})
    incremental=[]
    if args.dataset=='emotwics' and args.split=='test':
        for target,reference_condition in [('intensity','category'),('joint','category'),('intensity_oracle','category_oracle'),('joint_oracle','category_oracle')]:
            controls={g['id']:g for g in gs if g['condition']==reference_condition}
            for band in ['all','low','medium','high']:
                matched=[g for g in gs if g['condition']==target and g['id'] in controls
                    and g['key'] in quality and controls[g['id']]['key'] in quality
                    and (band=='all' or ('low' if g['intensity']<=2 else 'medium' if g['intensity']==3 else 'high')==band)]
                for score in SCORES:
                    if not matched:continue
                    difference=[quality[g['key']][score]-quality[controls[g['id']]['key']][score] for g in matched]
                    incremental.append({'condition':target,'reference':reference_condition,'band':band,'metric':score,
                                        **paired_mean(difference,args.bootstrap,args.seed)})
        write_json(folder/'intensity_beyond_category.json',incremental)
        csv_save(folder/'intensity_beyond_category.csv',incremental)
    write_json(folder/'evaluation_summary.json',{'table':table,'pairwise':pair_table,
        'origin_counts':dict(Counter(r.get('origin',{}).get('method','unknown') for r in gs)),
        'capability_summary':str(output/'capability/summary.json') if (output/'capability/summary.json').exists() else None,
        'notes':'One task per conversation. Paired bootstrap; descriptive CIs. Strategy alignment is a train-only classifier proxy.'})
    if table:
        keys=list(dict.fromkeys(k for row in table for k in row));csv_save(folder/'response_evaluation.csv',[{k:r.get(k) for k in keys} for r in table])
    csv_save(folder/'pairwise_evaluation.csv',pair_table)
    write_json(folder/'failure_cases.json',cases)
    # Keep legacy and corrected tables explicitly distinct instead of silently mixing protocols.
    legacy=args.source/args.dataset/'test/analysis.json'
    if legacy.exists() and not (output/'reused_legacy_quality.json').exists():
        write_json(output/'reused_legacy_quality.json',{'source':str(legacy),'sha256':file_digest(legacy),'protocol':'legacy current-input/prompt-oracle','results':read(legacy)})
    print(folder/'evaluation_summary.json')


def main():
    from gemma_sae import add_model_args
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['audit','prepare','generate','judge','freeze','metrics','aggregate'])
    p.add_argument('--dataset',choices=['esconv','emotwics'],default='esconv')
    p.add_argument('--source',type=Path,default=ROOT/'results/document_stage2')
    p.add_argument('--root',type=Path,default=ROOT/'results/stage2_corrected')
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--alphas',type=float,nargs='+',default=[-2.,-1.,0.,1.,2.])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--judge-batch-size',type=int,default=8)
    p.add_argument('--metric-batch-size',type=int,default=16)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--bert-model',default='bert-base-multilingual-cased')
    p.add_argument('--intensity-top-k', type=int, help='Maximum strict ranked arousal factors in total for EmoTwiCS')
    p.add_argument('--category-top-k', type=int, help='Maximum strict ranked factors per emotion label')
    p.add_argument('--feature-pooling', choices=['sae_max', 'sae_frequency'], default='sae_max',
                   help='Factor discovery pooling. Routing probes remain fixed.')
    p.add_argument('--layer',type=int,default=17,choices=[17])
    add_model_args(p);args=p.parse_args()
    if args.category_top_k is not None and args.category_top_k < 1:
        p.error('--category-top-k requires a positive count')
    if args.intensity_top_k is not None and args.intensity_top_k < 1:
        p.error('--intensity-top-k requires a positive count')
    if args.source.resolve()==args.root.resolve():p.error('Corrected root must differ from immutable legacy source')
    if args.limit<0 or min(args.batch_size,args.judge_batch_size,args.metric_batch_size)<1 or args.bootstrap<100:p.error('Invalid limits/batch/bootstrap settings')
    globals()[args.command](args)


if __name__=='__main__':main()
