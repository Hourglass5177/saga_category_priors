"""Serialized center-motion controls after the completed backbone comparison."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from server_continue import RUNTIME, LAUNCH, attempts, write
from server_scannetpp import BASELINE, PREFIX, PREPARED, SCENES, WORK

ROOT = WORK/'position-control'


def status(stage, **extra):
    row = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **extra)
    write(ROOT/'status.json', row)
    print(json.dumps(row), flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    os.chown(ROOT, 1000, 1000)
    lock = (ROOT/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    repair = json.loads(Path('/mnt/data/3dgs-research/outputs/joint-instance-backbone-repair-20261017/status.json').read_text())
    if repair['stage'] != 'complete':
        raise RuntimeError('Wait for the complete A/B comparison')
    write(ROOT/'protocol.json', dict(scenes=list(SCENES), arms=['free', 'fixed_centers'],
        updates=5000, initialization_points=100000, seed=0, memory_budget_bytes=8*1024**3,
        difference='XYZ learning rate: original schedule versus exactly zero',
        shared='Original RGB L1+SSIM, SH0, 64 frames/per-frame cameras, no densification/pruning, other learning rates unchanged',
        diagnostic_only=True, instance_labels_used_for_training=False,
        limitation='This isolates center movement at fixed topology, not the full original densification mechanism.',
        original_reconstructions_and_targets_preserved=True))
    for sid in SCENES:
        for arm in ('free', 'fixed_centers'):
            name = 'position-'+sid+'-'+arm.replace('_','-')
            task_id = PREFIX+name
            previous = [x for x in attempts() if x['task_id'] == task_id]
            if previous:
                if previous[-1]['status'] == 'complete':
                    continue
                raise RuntimeError('Previous attempt needs diagnosis, no automatic retry: '+task_id)
            target = ROOT/arm/'scenes'/sid
            target.mkdir(parents=True, exist_ok=True)
            for parent in (ROOT/arm, ROOT/arm/'scenes', target):
                os.chown(parent, 1000, 1000)
            for entry in ('fastRecon','scene_preparation_manifest.json'):
                link = target/entry
                expected = PREPARED/sid/entry
                if link.exists() or link.is_symlink():
                    if link.resolve() != expected.resolve():
                        raise ValueError('Unexpected input link')
                else:
                    link.symlink_to(expected)
            while True:
                active = [x for x in attempts() if x['status'] == 'running']
                free = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'], text=True).strip())
                if not active and free >= 10240 and shutil.disk_usage(ROOT).free >= 20*1024**3:
                    break
                status('waiting_for_resources', next_stage=name, free_gpu_mib=free)
                time.sleep(30)
            job = dict(id=task_id, argv=[*BASELINE, 'run_scannetpp_position_control.py', '--scene',sid,
                '--arm',arm,'--root',str(ROOT)], cwd='/saga-runtime/joint-instance', training_scenes=[sid],
                purpose='Paired center-motion diagnostic, 5000 updates at fixed 100k topology; no instance labels; 8 GiB cap',
                required_inputs=[str(target/'scene_preparation_manifest.json'),str(target/'fastRecon/dense/sparse/0/points3D.ply')])
            path = ROOT/(name+'-job.json')
            write(path,job); os.chown(path,1000,1000)
            status(name)
            with (ROOT/(name+'.log')).open('ab') as log:
                result = subprocess.run([str(RUNTIME),'dev2','--scannetpp-shared','--gpu','--ledger-write',
                    LAUNCH,'supervised.py','--job',str(path)], stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Diagnose before any recovery: '+name)
    status('controls_complete', next='Compare identical initial state/camera sequence, geometry, RGB fit and unchanged 5cm label mapping; instance learning still pending')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=repr(error))
        raise
