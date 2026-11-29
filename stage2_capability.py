"""General-capability diagnostics by replaying frozen Stage 2 interventions.

ARC-Easy test and HellaSwag validation: zero-shot continuation accuracy and
character-length-normalized accuracy. WikiText-2 raw test: sliding-window token PPL.
This tests fixed intervention profiles, not an emotion router on benchmark inputs.
"""
import argparse
import math
import re
import time
from collections import defaultdict, Counter
from pathlib import Path
import json
import numpy as np
import torch

from emotion_common import ROOT, load_token_stats, write_json
from stage2_protocol import digest, file_digest, lock_config, read_jsonl, unique, paired_mean
from stage2_study import atomic_jsonl, csv_save
from gemma_sae import add_model_args, resolve_device, load_gemma, load_sae, decoder_layers, Steerer


def profiles(rows, count, seed):
    groups = defaultdict(dict)
    for row in rows:
        condition = row['condition']
        if condition == 'none' or condition.startswith('oracle') or condition.endswith('_oracle'):
            continue
        features, coefficients = row['features'], row['coefficients']
        signature = digest([features, coefficients])
        groups[condition].setdefault(signature, row)
    result = [{'profile': 'none', 'condition': 'none', 'features': [], 'coefficients': [], 'alpha': 0.}]
    rng = np.random.default_rng(seed)
    for condition, options in sorted(groups.items()):
        keys = sorted(options)
        selected = keys if count == 0 else list(rng.permutation(keys)[:count])
        for signature in selected:
            row = options[signature]
            result.append({'profile': condition + '_' + signature[:12], 'condition': condition,
                           **{k: row[k] for k in ['features', 'coefficients', 'alpha']},
                           'source_id': row['id'], 'available_unique_profiles': len(keys),
                           'no_effect': not any(row['coefficients'])})
    return result


def clean(text):
    return re.sub(r'\[.*?\]', '', text.strip().replace(' [title]', '. ')).replace('  ', ' ')


def multiple_choice(task, row):
    if task == 'arc_easy':
        choices = row['choices']
        return ('Question: ' + row['question'] + '\nAnswer:', choices['text'],
                choices['label'].index(row['answerKey']))
    context = row['ctx_a'] + ' ' + row['ctx_b'].capitalize()
    return (clean(row['activity_label'] + ': ' + context), [clean(s) for s in row['endings']], int(row['label']))


def windows(length, context, stride):
    """Each target position 1..N-1 is counted once; earlier overlap is context only."""
    end, previous = min(length, context), 1
    while end > 1:
        yield max(0, end - context), end, previous
        if end == length:
            return
        previous = end
        end = min(length, end + stride)


def token_scores(model, device, prefix, targets):
    """Teacher force one token at a time, preserving the steering intervention in KV cache."""
    if not prefix or not targets:
        raise ValueError('Nonempty prefix and target tokens required')
    scores = []
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
        for i, token in enumerate(targets):
            scores.append(float(out.logits[0, -1].float().log_softmax(-1)[token]))
            if i + 1 < len(targets):
                out = model(input_ids=torch.tensor([[token]], device=device),
                            past_key_values=out.past_key_values, use_cache=True)
    return scores


def accuracy_summary(rows, baseline, bootstrap, seed):
    result = {'n': len(rows)}
    for metric in ['correct', 'correct_norm']:
        values = [r[metric] for r in rows]
        paired = [r[metric] - baseline[r['id']][metric] for r in rows]
        stat = paired_mean(values, bootstrap, seed)
        result[metric] = {'accuracy': float(np.mean(values)), 'ci95': stat['ci95'],
                          'change_vs_none': paired_mean(paired, bootstrap, seed)}
    return result


def summarize(records, plan, output, bootstrap, seed):
    table = []
    for task in ['arc_easy', 'hellaswag', 'wikitext2']:
        base = {r['id']: r for r in records if r['task'] == task and r['profile'] == 'none'}
        for profile in plan:
            rows = [r for r in records if r['task'] == task and r['profile'] == profile['profile']]
            if not rows or {r['id'] for r in rows} != set(base):
                raise ValueError('Incomplete paired benchmark coverage')
            item = {'task': task, 'profile': profile['profile'], 'condition': profile['condition']}
            if task != 'wikitext2':
                item.update(accuracy_summary(rows, base, bootstrap, seed))
            else:
                nll, tokens = sum(r['nll'] for r in rows), sum(r['tokens'] for r in rows)
                base_nll = sum(r['nll'] for r in base.values())
                base_tokens = sum(r['tokens'] for r in base.values())
                if tokens != base_tokens or not tokens:
                    raise ValueError('Mismatched WikiText token counts')
                log_ratio = (nll - base_nll) / tokens
                rng = np.random.default_rng(seed)
                diffs = []
                if len(rows) > 1:
                    for _ in range(bootstrap):
                        sampled = rng.integers(len(rows), size=len(rows))
                        total = sum(rows[i]['tokens'] for i in sampled)
                        diffs.append(sum(rows[i]['nll'] - base[rows[i]['id']]['nll'] for i in sampled) / total)
                item.update(n_scored_tokens=tokens, mean_nll=nll / tokens, perplexity=math.exp(nll / tokens),
                            perplexity_ratio_vs_none=math.exp(log_ratio), mean_nll_change_vs_none=log_ratio,
                            log_ppl_ratio_ci95=np.percentile(diffs, [2.5, 97.5]).tolist() if diffs else None)
            table.append(item)
    write_json(output / 'summary.json', {'table': table, 'profiles': plan,
        'origin_counts': dict(Counter(r.get('origin','existing_original_inference') for r in records)),
        'note': 'Fixed frozen-intervention replay, not benchmark emotion routing. Profiles are not independent benchmark samples. PPL intervals resample target windows with shared context and are descriptive.'})
    csv_save(output / 'summary.csv', [{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                                     for row in harmonize(table)])


def harmonize(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    return [{k: row.get(k) for k in keys} for row in rows]


def main(args):
    from stage2_fast import Journal, batched_token_scores, check_equivalence
    from tqdm.auto import tqdm
    study = args.root / args.dataset
    missing=[str(p) for p in [study/'frozen.json',study/'test/protocol.json',study/'test/generations.jsonl'] if not p.is_file()]
    if missing:
        raise ValueError('Capability prerequisites missing: '+', '.join(missing)+
            f'. Resume validation and test generation first: bash scripts/run_stage2_remaining.sh all {args.dataset}')
    frozen = json.loads((study / 'frozen.json').read_text())
    protocol = json.loads((study / 'test/protocol.json').read_text())
    if protocol['contract'] != frozen['contract']:
        raise ValueError('Test contract differs from freeze')
    for name, sha in frozen['validation_files'].items():
        if file_digest(study / 'validation' / name) != sha:
            raise ValueError('Validation changed after freeze')
    generations = read_jsonl(study / 'test/generations.jsonl')
    expected = {(c, a, i) for c, a in protocol['plan'] for i in protocol['ids']}
    if set(unique(generations)) != expected:
        raise ValueError('Finish frozen test generation first')
    plan = profiles(generations, args.profiles_per_condition, args.seed)
    output = study / args.output
    if args.output in ('test', 'validation'):
        raise ValueError('Use a separate capability output directory')
    old_config = output / 'config.json'
    prior = json.loads(old_config.read_text()) if old_config.exists() else None
    existing_path = output / 'records.jsonl'
    if prior and (args.summarize_only or (output / 'summary.json').exists()):
        if prior['generation_sha256'] != file_digest(study / 'test/generations.jsonl') or prior['profiles'] != plan:
            raise ValueError('Existing capability results have different source/profiles')
        if any(prior[k] != getattr(args, k) for k in ['seed','limit','wiki_tokens','context','stride','bootstrap']):
            raise ValueError('Settings differ from saved capability evaluation')
        records = list(Journal(existing_path).records.values())
        if args.summarize_only:
            summarize(records, plan, output, args.bootstrap, args.seed)
        else:
            print('Reusing completed capability summary:', output / 'summary.json')
        return
    if args.summarize_only:
        raise ValueError('No existing capability configuration to summarize')
    from datasets import load_dataset
    from huggingface_hub import HfApi
    specs = {'arc_easy': ('allenai/ai2_arc', 'ARC-Easy', 'test'),
             'hellaswag': ('Rowan/hellaswag', None, 'validation'),
             'wikitext2': ('Salesforce/wikitext', 'wikitext-2-raw-v1', 'test')}
    reusable_configs = [(p, json.loads((p/'config.json').read_text())) for p in args.reuse_from if (p/'config.json').exists()]
    datasets, metadata = {}, {}
    for task, (repo, subset, split) in specs.items():
        revision = prior['benchmarks'][task]['revision'] if prior else reusable_configs[0][1]['benchmarks'][task]['revision'] if reusable_configs else HfApi().dataset_info(repo).sha
        data = load_dataset(repo, subset, split=split, revision=revision)
        datasets[task] = data
        metadata[task] = {'repo': repo, 'subset': subset, 'split': split, 'revision': revision,
                          'fingerprint': data._fingerprint, 'full_rows': len(data)}
    config = {'version': 1, 'generation_sha256': file_digest(study / 'test/generations.jsonl'),
              'frozen_sha256': file_digest(study / 'frozen.json'), 'profiles': plan, 'seed': args.seed,
              'benchmarks': metadata, 'limit': args.limit, 'wiki_tokens': args.wiki_tokens,
              'context': args.context, 'stride': args.stride, 'bootstrap': args.bootstrap,
              'mc_normalization': 'sum log likelihood and divide by continuation character count',
              'ppl': 'raw text joined by two newlines; no added BOS; sliding window, incremental KV; first corpus token unscored'}
    lock_config(output / 'config.json', config, [output / 'records.jsonl'])
    # Import only benchmark-equivalent frozen interventions; never overwrite sources.
    journal = Journal(existing_path)
    def effective_profile(p, dataset):
        from stage2_remaining import effective
        vector=effective(p['features'],p['coefficients'])
        # Training SD units differ by corpus; only no-effect interventions transfer across corpora.
        return digest([dataset if vector else None,vector])
    reusable_baseline_ids = {}
    for source_dir, source_config in reusable_configs:
        fields = ['benchmarks','limit','wiki_tokens','context','stride','mc_normalization','ppl']
        if any(source_config.get(k) != config.get(k) for k in fields):
            print('Not importing incompatible benchmark protocol:',source_dir);continue
        source_model = source_dir.parent/'test/model.json'
        target_model = study/'test/model.json'
        if not source_model.exists() or not target_model.exists():continue
        sm,tm=json.loads(source_model.read_text()),json.loads(target_model.read_text())
        if sm['sae']!=tm['sae'] or any(sm['model'][k]!=tm['model'][k] for k in ['repo','revision','dtype']):continue
        source_profiles={p['profile']:effective_profile(p,source_dir.parent.name) for p in source_config['profiles']}
        equivalent={}
        for p in plan:equivalent.setdefault(effective_profile(p,args.dataset),[]).append(p)
        imported=0
        for row in read_jsonl(source_dir/'records.jsonl'):
            for target in equivalent.get(source_profiles.get(row['profile']),[]):
                key=f'{target["profile"]}|{row["task"]}|{row["id"]}'
                if key not in journal.records:
                    journal.add({**row,'key':key,'profile':target['profile'],'origin':str(source_dir/'records.jsonl')})
                    imported+=1
            if row['profile']=='none' and (source_dir/'summary.json').exists():
                reusable_baseline_ids.setdefault(row['task'],set()).add(row['id'])
        print('Imported compatible saved benchmark records:',imported,'from',source_dir,flush=True)
    if reusable_baseline_ids and all({r['id'] for r in journal.records.values() if r['profile']==p['profile'] and r['task']==t}==reusable_baseline_ids.get(t,set())
            for p in plan for t in ['arc_easy','hellaswag','wikitext2']):
        summarize(list(journal.records.values()),plan,output,args.bootstrap,args.seed)
        print('All benchmark predictions reused; no model load:',output/'summary.json');return
    for key, value in frozen['contract']['options'].items():
        setattr(args, key, value)
    layer = frozen['contract'].get('layer')
    # Older study contracts store the layer through the signed strict feature sets.
    sets = json.loads((study / 'strict_sets.json').read_text())
    if digest(sets) != frozen['contract']['sets']:
        raise ValueError('Strict feature sets changed')
    layer = sets['layer'] if layer is None else layer
    device = resolve_device(args.device)
    tok, model, info = load_gemma(args, device)
    sae, sae_info = load_sae(layer, args, device)
    source = json.loads((study / 'test/model.json').read_text())
    if any(info[k] != source['model'][k] for k in ['repo', 'revision', 'dtype']) or sae_info != source['sae']:
        raise ValueError('Capability model/SAE must match generation')
    if args.context > model.config.max_position_embeddings:
        raise ValueError('WikiText context exceeds model context')
    steer = Steerer(sae, decoder_layers(model)[layer], load_token_stats(args.dataset, layer)['sd'])
    path = output / 'records.jsonl'
    journal = Journal(path)
    saved = journal.records
    steer.track_stats = False
    equivalence = []
    if args.scoring == 'batched':
        # Nonzero synthetic coefficient also checks hooks when frozen alpha is zero.
        probe = next((p for p in plan if any(p['coefficients'])), None)
        if probe is None:
            feature = next((f for p in plan for f in p['features']), next(f for fs in sets['category'].values() for f in fs))
            probe = {'features': [feature], 'coefficients': [1.], 'profile': 'nonzero_hook_check'}
        equivalence.append(check_equivalence(model, device, tok, steer, probe, args.equivalence_tolerance))
    lock_config(output / 'execution_' / (args.scoring + '.json'),
        {'scoring': args.scoring, 'batch_size': args.batch_size, 'semantic_protocol': file_digest(output / 'config.json'),
         'equivalence_tolerance': args.equivalence_tolerance})
    if equivalence:
        write_json(output / 'batched_equivalence.json', equivalence)
    wiki_cache_path=output/'wiki_token_ids.json'
    wiki_signature=digest({'benchmark':metadata['wikitext2'],'tokenizer':{k:info[k] for k in ['repo','revision']},
                           'wiki_tokens':args.wiki_tokens,'join':'two newlines, no special tokens'})
    if wiki_cache_path.exists():
        wiki_cache=json.loads(wiki_cache_path.read_text())
        if wiki_cache['signature']!=wiki_signature:raise ValueError('WikiText token cache mismatch')
        token_ids=wiki_cache['ids']
    else:
        token_ids = tok('\n\n'.join(datasets['wikitext2']['text']), add_special_tokens=False)['input_ids']
        if args.wiki_tokens:
            token_ids = token_ids[:args.wiki_tokens]
        write_json(wiki_cache_path,{'signature':wiki_signature,'ids':token_ids})
    if len(token_ids) < 2:
        raise ValueError('WikiText input needs at least two tokens')
    def set_profile(profile):
        steer.set([profile['features']] if profile['features'] else None,
                  [profile['coefficients']] if profile['features'] else None)
    def score_batch(sequences, profile):
        if args.scoring == 'batched':
            return batched_token_scores(model, device, sequences, steer, [profile]*len(sequences), tok.pad_token_id or tok.eos_token_id)
        result = []
        for prefix, target in sequences:
            set_profile(profile)
            result.append(token_scores(model, device, prefix, target))
        return result
    # Tokenize once, outside profile loops. Cached on disk to resume across launches.
    cache_path = output / 'tokenized.json'
    cache_signature = digest({'config': config, 'tokenizer': info})
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        if cache['signature'] != cache_signature:
            raise ValueError('Token cache provenance mismatch')
        mc_cache = cache['items']
    else:
        mc_cache = {}
        for task in ['arc_easy', 'hellaswag']:
            data = datasets[task]
            indices = list(range(len(data)))
            if args.limit:
                indices = sorted(np.random.default_rng(args.seed).permutation(indices)[:args.limit].tolist())
            mc_cache[task] = []
            for i in indices:
                prompt, choices, gold = multiple_choice(task, data[i])
                prefix = tok(prompt, add_special_tokens=True)['input_ids']
                targets = [tok(' '+choice, add_special_tokens=False)['input_ids'] for choice in choices]
                mc_cache[task].append({'id': str(i), 'prefix': prefix, 'targets': targets, 'gold': gold,
                                       'lengths': [max(1,len(c)) for c in choices]})
        write_json(cache_path, {'signature': cache_signature, 'items': mc_cache})
    started = time.perf_counter()
    try:
        for profile in plan:
            print('Capability profile:', profile['profile'], flush=True)
            for task in ['arc_easy', 'hellaswag']:
                todo = [r for r in mc_cache[task] if f'{profile["profile"]}|{task}|{r["id"]}' not in saved]
                for row in tqdm(todo, desc=profile['profile']+' '+task):
                    sequences = [(row['prefix'], t) for t in row['targets']]
                    if any(len(p)+len(t)>model.config.max_position_embeddings for p,t in sequences):
                        raise ValueError('Benchmark continuation exceeds context')
                    scores = []
                    for b in range(0,len(sequences),args.batch_size):
                        scores.extend(sum(v) for v in score_batch(sequences[b:b+args.batch_size],profile))
                    normalized = [v/n for v,n in zip(scores,row['lengths'])]
                    key = f'{profile["profile"]}|{task}|{row["id"]}'
                    journal.add({'key':key,'task':task,'id':row['id'],'profile':profile['profile'],
                        'gold':row['gold'],'log_scores':scores,'correct':int(np.argmax(scores)==row['gold']),
                        'correct_norm':int(np.argmax(normalized)==row['gold']),'execution':args.scoring,'origin':'new_inference'})
            todo = [(start,end,score_start) for start,end,score_start in windows(len(token_ids),args.context,args.stride)
                    if f'{profile["profile"]}|wikitext2|{end}' not in saved]
            for b in tqdm(range(0,len(todo),args.batch_size),desc=profile['profile']+' WikiText-2 batches'):
                batch = todo[b:b+args.batch_size]
                sequences = [(token_ids[start:start+1],token_ids[start+1:end]) for start,end,_ in batch]
                values = score_batch(sequences,profile)
                for (start,end,score_start), scores in zip(batch,values):
                    selected = scores[max(0,score_start-start-1):]
                    key = f'{profile["profile"]}|wikitext2|{end}'
                    journal.add({'key':key,'task':'wikitext2','id':str(end),'profile':profile['profile'],
                        'nll':-sum(selected),'tokens':len(selected),'execution':args.scoring,'origin':'new_inference'})
            print(f'Completed {profile["profile"]}; elapsed {time.perf_counter()-started:.1f}s',flush=True)
    finally:
        steer.remove()

    summarize(list(saved.values()), plan, output, args.bootstrap, args.seed)
    print(output / 'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-from', type=Path, action='append', default=[], help='Import only compatible saved benchmark records')
    parser.add_argument('--summarize-only', action='store_true', help='Saved records only, no model/data downloads')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--scoring', choices=['batched','sequential'], default='batched')
    parser.add_argument('--equivalence-tolerance', type=float, default=.03)
    parser.add_argument('--dataset', choices=['esconv', 'emotwics'], required=True)
    parser.add_argument('--root', type=Path, default=ROOT / 'results/document_stage2')
    parser.add_argument('--output', default='capability')
    parser.add_argument('--profiles-per-condition', type=int, default=1, help='0=all unique frozen profiles; default 1 sampled independently of benchmark scores')
    parser.add_argument('--limit', type=int, default=0, help='0=full MC splits; otherwise fixed random subset')
    parser.add_argument('--wiki-tokens', type=int, default=0, help='0=full WikiText token stream')
    parser.add_argument('--context', type=int, default=1024)
    parser.add_argument('--stride', type=int, default=512)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    add_model_args(parser)
    args = parser.parse_args()
    if args.batch_size < 1: parser.error('batch-size must be positive')
    if min(args.limit, args.wiki_tokens, args.profiles_per_condition) < 0 or not 1 <= args.stride < args.context or args.bootstrap < 100:
        parser.error('Require nonnegative limits/profiles, 1 <= stride < context, bootstrap >= 100')
    main(args)
