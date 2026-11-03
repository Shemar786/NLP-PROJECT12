"""Detached, locked, checkpointed ESConv Stage 2 runner. No fabricated human ratings."""
import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from stage2_protocol import atomic_json, bind_config, sha256

STOP = threading.Event()


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_activations(config):
    project, run = Path(config['project']), Path(config['run_dir'])
    old = json.loads((project/'results/stage1/esconv/manifest.json').read_text())
    new = json.loads((run/'activations/stage1/esconv/manifest.json').read_text())
    for key in ('ids', 'splits', 'split_seed', 'max_tokens', 'status'):
        if new[key] != old[key]:
            raise ValueError('Regenerated activation alignment mismatch: '+key)
    if new['model']['revision'] != old['model']['revision'] or new['model']['dtype'] != old['model']['dtype']:
        raise ValueError('Regenerated activations use a different model')
    layer = str(config['layer']); a, b = old['layers'][layer], new['layers'][layer]
    if a['sae'] != b['sae'] or a['train_tokens'] != b['train_tokens']:
        raise ValueError('SAE or training-token provenance mismatch')
    if b.get('hook_alignment_max_abs_difference', 1) > 1e-4:
        raise ValueError('Residual hook alignment failed')
    if abs(a['mean_fvu']-b['mean_fvu']) > .03 or abs(a['mean_l0']-b['mean_l0'])/max(a['mean_l0'],1) > .05:
        raise ValueError('Regenerated diagnostics differ materially from Stage 1; manual review required')
    atomic_json(run/'activation_alignment_check.json', {'status':'passed',
        'n_examples':len(new['ids']), 'original_mean_fvu':a['mean_fvu'],
        'regenerated_mean_fvu':b['mean_fvu'], 'original_mean_l0':a['mean_l0'],
        'regenerated_mean_l0':b['mean_l0'], 'training_tokens':b['train_tokens'],
        'note':'Feature sets remain those selected in Stage 1; only missing activation artifacts were regenerated.'})


class Pipeline:
    def __init__(self, path):
        self.config_path = Path(path).resolve()
        self.config = json.loads(self.config_path.read_text())
        self.root = Path(__file__).resolve().parent
        self.run = Path(self.config['run_dir'])
        self.run.mkdir(parents=True, exist_ok=True)
        self.lock = (self.run/'runner.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if socket.gethostname().split('.')[0] != self.config['host']:
            raise ValueError('Wrong server; expected '+self.config['host'])
        self.env = dict(os.environ, HF_HOME=self.config['scratch']+'/huggingface',
            EMOTION_PROJECT_ROOT=self.config['project'], EMOTION_STAGE1=str(self.run/'activations/stage1'),
            EMOTION_STAGE2=str(self.run), TOKENIZERS_PARALLELISM='false',
            OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', CPU_THREADS='4',
            PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES=str(self.config['gpu']))
        bind_config(self.run/'run_protocol.json', {'config':self.config,
            'source_sha256':{p.name:sha256(p) for p in sorted(self.root.glob('*.py'))}})
        status = self.run/'status.json'
        self.state = json.loads(status.read_text()) if status.exists() else {'steps':{},'created_utc':now()}
        self.state.update(pid=os.getpid(), host=socket.gethostname(),
            started_utc=now(), status='running', current_step='initializing', child_pid=None)
        self.save()

    def save(self, **kw):
        self.state.update(kw, heartbeat_utc=now())
        atomic_json(self.run/'status.json', self.state)

    def check_stop(self):
        if STOP.is_set():
            raise InterruptedError('Stop requested')

    def wait_gpu(self, name):
        while True:
            self.check_stop()
            p = subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                '--format=csv,noheader,nounits'], capture_output=True,text=True,check=True)
            row = next((l for l in p.stdout.splitlines() if int(l.split(',')[0])==self.config['gpu']), None)
            if row is None:
                raise RuntimeError('Configured GPU is unavailable')
            _, free, utilization = [int(v.strip()) for v in row.split(',')]
            self.save(status='waiting_for_gpu', current_step=name, gpu_free_mb=free,
                      gpu_utilization_percent=utilization)
            if free >= self.config['gpu_min_free_mb']:
                self.save(status='running')
                return
            STOP.wait(self.config['gpu_poll_seconds'])

    def step(self, name, command, outputs, gpu=False, attempts=1):
        outputs = [Path(p) for p in outputs]
        previous = self.state['steps'].get(name, {})
        if previous.get('status')=='complete':
            if all(p.is_file() and sha256(p)==previous['outputs_sha256'].get(str(p)) for p in outputs):
                print('CHECKPOINT',name,flush=True)
                return
            raise ValueError('Completed-step artifacts changed: '+name)
        logdir = self.run/'logs'; logdir.mkdir(exist_ok=True)
        for attempt in range(attempts):
            self.check_stop()
            if gpu:
                self.wait_gpu(name)
            entry = {'status':'running','started_utc':now(),'command':command,
                     'attempt':int(previous.get('attempt',0))+attempt+1,'log':str(logdir/(name+'.log'))}
            self.state['steps'][name] = entry
            self.save(status='running',current_step=name)
            print('START',name,now(),flush=True)
            with (logdir/(name+'.log')).open('ab',buffering=0) as log:
                proc = subprocess.Popen(command,cwd=self.root,env=self.env,stdin=subprocess.DEVNULL,
                                        stdout=log,stderr=subprocess.STDOUT)
                self.save(child_pid=proc.pid)
                while proc.poll() is None:
                    if STOP.wait(5):
                        proc.terminate()
                        try:proc.wait(15)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
                        self.save(child_pid=None)
                        raise InterruptedError('Stop requested')
                    self.save()
            self.save(child_pid=None)
            if proc.returncode==0:
                if not all(p.is_file() for p in outputs):
                    raise RuntimeError('Expected output missing after '+name)
                entry.update(status='complete',finished_utc=now(),return_code=0,
                             outputs_sha256={str(p):sha256(p) for p in outputs})
                self.save()
                print('DONE',name,now(),flush=True)
                return
            entry.update(status='failed',return_code=proc.returncode,finished_utc=now())
            self.save()
            if attempt+1<attempts:
                self.save(status='retrying',current_step=name)
                STOP.wait(30)
        raise RuntimeError(f'{name} failed (exit {proc.returncode}); see {entry["log"]}')

    def execute(self):
        c = self.config; py = sys.executable; r = self.run
        gemma = ['--model-dir',c['model_dir'],'--sae-dir',c['sae_dir'],'--device','cuda',
                 '--dtype','float16','--cpu-threads','4']
        self.step('prepare_assets',[py,'prepare_assets.py','--config',str(self.config_path)],
                  [r/'input_manifest.json',r/'scientific_caveats.json',
                   Path(c['sae_dir'])/'download_verification.json',Path(c['judge_dir'])/'download_verification.json'],attempts=3)
        self.step('technical_check',[py,'technical_check.py','--config',str(self.config_path)],
                  [r/'technical_check.json'])
        extracted = r/f'activations/stage1/esconv/layer_{c["layer"]}'
        self.step('regenerate_layer17',[py,'stage1_extract.py','--dataset','esconv',
            '--layers',str(c['layer']),'--limit','0','--max-tokens',str(c['max_input_tokens']),
            '--batch-size',str(c['extract_batch_size']),*gemma],
            [r/'activations/stage1/esconv/manifest.json',extracted/'sae_max.npz',extracted/'token_stats.npz'],gpu=True)
        verify_activations(c)
        common = ['--layer',str(c['layer']),'--unit',c['unit'],'--batch-size',str(c['generation_batch_size']),
                  '--max-new-tokens',str(c['max_new_tokens']),'--seed',str(c['seed']),
                  '--random-sets',str(c['random_sets']),*gemma]
        for split, n in [('validation',c['validation_n']),('test',c['test_n'])]:
            self.step(split+'_generate',[py,'stage2_generate.py','--split',split,'--n',str(n),
                '--alphas',*[str(a) for a in c['alphas']],*common],
                [r/split/'generations.jsonl',r/split/'generation_config.json',r/split/'sample.json'],gpu=True)
            self.step(split+'_judge',[py,'stage2_judge.py','--split',split,
                '--judge-model',c['judge_dir'],'--device','cuda','--dtype','bfloat16',
                '--batch-size',str(c['judge_batch_size']),'--max-new-tokens','128','--cpu-threads','4'],
                [r/split/'judgments_pointwise.jsonl',r/split/'judgments_pairwise.jsonl',r/split/'judge_config.json'],gpu=True)
            self.step(split+'_analyze',[py,'stage2_analyze.py','--split',split,
                '--bootstrap',str(c['bootstrap']),'--seed',str(c['seed'])],
                [r/split/'analysis.json',r/split/'condition_summary.csv']+([r/'frozen_config.json'] if split=='validation' else []))
        self.step('human_sheets',[py,'stage2_human_eval.py','build','--raters',str(c['raters']),
             '--seed',str(c['seed'])], [r/'human_eval/build_manifest.json',r/'human_eval/key.csv',
                *[r/f'human_eval/sheet_rater{i+1}.csv' for i in range(c['raters'])]])
        atomic_json(r/'AUTOMATED_RUN_COMPLETE.json', {'status':'awaiting_actual_human_ratings',
            'finished_utc':now(),'dataset':'ESConv','validation_n':c['validation_n'],'test_n':c['test_n'],
            'human_ratings':'Blank templates only; no human study has been performed by this pipeline.',
            'scope':'No new base-model training; Gemma inference and SAE activation interventions.',
            'caveats_file':str(r/'scientific_caveats.json')})
        self.save(status='awaiting_human_ratings',current_step='automated_steps_complete',finished_utc=now())


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    args=p.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:STOP.set())
    signal.signal(signal.SIGINT,lambda *_:STOP.set())
    worker=Pipeline(args.config)
    try:
        worker.execute()
    except BaseException as e:
        worker.save(status='stopped' if isinstance(e,InterruptedError) else 'failed',
                    error=str(e),finished_utc=now())
        traceback.print_exc()
        raise SystemExit(130 if isinstance(e,InterruptedError) else 1)


if __name__=='__main__':main()
