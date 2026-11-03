"""Detached figure worker: wait for completed analysis, then render real data."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone


def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));os.replace(temp,path)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['start','worker','status','stop']);p.add_argument('--run-dir',required=True)
    a=p.parse_args();run=Path(a.run_dir);run.mkdir(parents=True,exist_ok=True)
    stop=run/'plot_stop.flag';status=run/'plot_status.json'
    if a.command=='stop':stop.touch();print('Figure-worker stop requested');return
    if a.command=='status':print(status.read_text() if status.exists() else 'Not started');return
    lock=(run/'plot_worker.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('Figure worker already running');return
    if a.command=='start':
        stop.unlink(missing_ok=True)
        fcntl.flock(lock,fcntl.LOCK_UN)
        with (run/'plot_worker.log').open('ab',buffering=0) as log:
            worker=subprocess.Popen([sys.executable,'-u',__file__,'worker','--run-dir',str(run)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Detached figure worker started',worker.pid);return
    last=''
    while not stop.exists():
        state={'pid':os.getpid(),'heartbeat_utc':datetime.now(timezone.utc).isoformat(),'status':'waiting_for_results'}
        try:
            progress=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
            files=[]
            for split in ('validation','test'):
                path=run/split/'analysis.json'
                if progress.get('steps',{}).get(split+'_analyze',{}).get('status')=='complete' and path.exists():files.append(path)
            human=run/'human_eval/summary.json'
            if human.exists():files.append(human)
            signature=hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()
            if files and signature!=last:
                subprocess.run([sys.executable,str(Path(__file__).with_name('plot_results.py')),'--run-dir',str(run)],check=True)
                last=signature
            state['status']='figures_current_waiting_for_human_ratings' if files else 'waiting_for_results'
            if human.exists() and files:state['status']='complete';atomic(status,state);return
        except Exception as e:state.update(status='plot_retry_pending',error=str(e))
        atomic(status,state)
        for _ in range(60):
            if stop.exists():break
            time.sleep(1)
    atomic(status,{'status':'stopped','pid':os.getpid()})


if __name__=='__main__':main()
