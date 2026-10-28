"""Serial full-scene capacity probes; subsequent learning requires prepared supervision."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from server_continue import RUNTIME, LAUNCH, DEV2_PYTHON, attempts, write
from server_scannetpp import WORK, SCENES, PREFIX

ROOT=WORK/'learning'


def status(stage, **kwargs):
    value=dict(stage=stage,pid=os.getpid(),updated_at=time.time(),**kwargs)
    write(ROOT/'status.json',value)
    print(json.dumps(value),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--learn',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    os.chown(ROOT,1000,1000)
    lock=(ROOT/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sid in SCENES:
        task=PREFIX+'capacity-'+sid
        previous=[a for a in attempts() if a['task_id']==task]
        if previous:
            if previous[-1]['status']=='complete':
                continue
            raise RuntimeError('Diagnose previous capacity attempt before recovery: '+task)
        while True:
            active=[a for a in attempts() if a['status']=='running']
            free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if not active and free>=10240 and shutil.disk_usage(ROOT).free>=20*1024**3:
                break
            status('waiting_for_resources',scene_id=sid,free_gpu_mib=free)
            time.sleep(30)
        job=dict(id=task,argv=[DEV2_PYTHON,LAUNCH,'probe_scannetpp_capacity.py','--scene',sid],
            cwd='/saga-runtime/joint-instance',training_scenes=[sid],
            purpose='Complete original 5.35M/0.97M geometry, 142 slots, CUDA value/gradient equivalence, one probe update excluded from formal learning, 8 GiB cap',
            required_inputs=[str(WORK/'inputs-full-image'/(sid+'.npz'))])
        path=ROOT/('capacity-'+sid+'-job.json')
        write(path,job);os.chown(path,1000,1000)
        status('capacity_probe',scene_id=sid)
        with (ROOT/('capacity-'+sid+'.log')).open('ab') as log:
            result=subprocess.run([str(RUNTIME),'dev2','--scannetpp-shared','--gpu','--ledger-write',
                LAUNCH,'supervised.py','--job',str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Capacity probe failed; no automatic retry: '+sid)
    if not args.learn:
        status('capacity_complete',learning_started=False)
        return
    task=PREFIX+'surface-learning'
    previous=[a for a in attempts() if a['task_id']==task]
    if previous:
        raise RuntimeError('Learning already recorded; inspect it rather than restart: '+task)
    if any(a['status']=='running' for a in attempts()):
        raise RuntimeError('Another project job is active')
    for sid in SCENES:
        for path in (ROOT/'surface-targets-grid'/(sid+'.npz'),ROOT/'surface-targets-grid'/sid/'contributions.npz'):
            if not path.exists():
                raise FileNotFoundError(path)
    job=dict(id=task,argv=[DEV2_PYTHON,LAUNCH,'train_scannetpp_surface.py'],
        cwd='/saga-runtime/joint-instance',training_scenes=list(SCENES),
        purpose='Two official training scenes; all 142/53 objects and full original geometry; explicit set-valued surface GT supervision, 200 shared updates (100 per scene), objective probes discarded, 8 GiB cap, no elapsed cutoff',
        required_inputs=[str(ROOT/'surface-targets-grid'/(s+'.npz')) for s in SCENES])
    path=ROOT/'surface-learning-job.json';write(path,job);os.chown(path,1000,1000)
    status('surface_learning',learning_started=True,planned_updates=200)
    with (ROOT/'surface-learning.log').open('ab') as log:
        result=subprocess.run([str(RUNTIME),'dev2','--scannetpp-shared','--gpu','--ledger-write',
            LAUNCH,'supervised.py','--job',str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Surface learning failed; diagnose, preserve checkpoint, no automatic restart')
    status('learning_complete',report_pending=True)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        status('failed',error=repr(error))
        raise
