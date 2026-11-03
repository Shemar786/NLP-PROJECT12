"""Start/status/resume/stop the detached pipeline. Use through ./stage2.sh."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def lock_is_busy(run):
    run.mkdir(parents=True,exist_ok=True)
    with (run/'runner.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['start','resume','status','stop'])
    p.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    a=p.parse_args();config=Path(a.config).resolve();c=json.loads(config.read_text());run=Path(c['run_dir'])
    status_path=run/'status.json'
    state=json.loads(status_path.read_text()) if status_path.exists() else {}
    busy=lock_is_busy(run)
    if a.command=='status':
        print(json.dumps({'runner_alive':busy,'status':state,'main_log':str(run/'runner.log')},indent=2));return
    if a.command=='stop':
        if not busy:print('No active runner');return
        pid=state.get('pid')
        if not pid or not Path(f'/proc/{pid}/cmdline').exists():raise RuntimeError('Cannot identify runner safely')
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
        if b'run_pipeline.py' not in cmd or os.getpgid(pid)!=pid:raise RuntimeError('Runner identity check failed')
        os.kill(pid,signal.SIGTERM)
        print('Stop requested; current batch will terminate and saved records remain resumable.');return
    if busy:print('Runner is already active; no duplicate job started');return
    if state.get('status')=='awaiting_human_ratings':print('Automated steps already complete; human ratings are pending');return
    with (run/'launcher.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if lock_is_busy(run):print('Runner is already active');return
        with (run/'runner.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('run_pipeline.py')),
                '--config',str(config)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,cwd=Path(__file__).parent)
        for _ in range(100):
            if child.poll() is not None:raise RuntimeError('Runner exited during startup; inspect '+str(run/'runner.log'))
            if lock_is_busy(run):
                print(f'Detached runner started: PID {child.pid}; log: {run/"runner.log"}');return
            time.sleep(.1)
        raise RuntimeError('Runner startup not confirmed; inspect log before retrying')


if __name__=='__main__':main()
