"""Temporarily replace only our GPU job with supervised diagnostic steps.

Preserve the formal checkpoint and restore the controller/watcher even when a
diagnostic is rejected. Other projects' processes are never signalled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import zipfile

from server_continue import HOST, OUTPUT, RUNTIME, LAUNCH, DEV2_PYTHON, attempts, write

AUTHORIZATION = '2026-10-16 user authorized isolated performance comparison'


def identity(pid):
    try:
        path = Path('/proc') / str(pid)
        raw = (path/'stat').read_text()
        fields = raw[raw.rfind(')')+2:].split()
        if fields[0] in ('Z', 'X'):
            return None
        return dict(pid=pid, start=fields[19], argv=(path/'cmdline').read_bytes().split(b'\0')[:-1])
    except FileNotFoundError:
        return None


def owned_process(script, extra=None):
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        item = identity(int(p.name))
        if item and os.fsencode(script) in item['argv'] and (extra is None or os.fsencode(extra) in item['argv']):
            # Select the Python process, never Docker/sudo wrappers containing argv.
            if Path(os.fsdecode(item['argv'][0])).name.startswith('python'):
                found.append(item)
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one owned {script}: {[r["pid"] for r in found]}')
    return found[0]


def stop(item, signum):
    if identity(item['pid']) != item:
        raise RuntimeError('Owned process identity changed')
    os.kill(item['pid'], signum)


def wait_stopped(item):
    while identity(item['pid']) == item:
        time.sleep(.2)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def launch_background(script, log):
    with log.open('ab') as stream:
        child = subprocess.Popen(['/usr/bin/python3', str(script), *(['--joint'] if script.name=='server_continue.py' else [])],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    return child.pid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--token', required=True)
    parser.add_argument('--variants', nargs='+', default=['baseline', 'baseline', 'chunk32768', 'no_iteration_checkpoint', 'amp_bf16', 'baseline'])
    parser.add_argument('--scenes', nargs='+', default=['scene0191_00'])
    parser.add_argument('--modes', nargs='+', default=['category'])
    parser.add_argument('--profile-index', type=int, default=1)
    parser.add_argument('--expandable-allocator', action='store_true')
    args = parser.parse_args()
    if not args.token.replace('-', '').isalnum():
        raise ValueError('Invalid token')
    work = Path('/mnt/data/3dgs-research/outputs') / ('performance-' + args.token)
    work.mkdir(exist_ok=False)
    os.chown(work, 1000, 1000)
    checkpoint = OUTPUT/'training/category/checkpoint.pt'
    with zipfile.ZipFile(checkpoint) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Existing checkpoint is not intact')
    base = 'joint-instance-20261015-train-category'
    active = [a for a in attempts() if a['status']=='running']
    if len(active)!=1 or not active[0]['task_id'].startswith(base):
        raise RuntimeError('Unexpected active GPU lease')
    controller = owned_process(HOST/'runtime/joint-instance/experiments/joint_instance/server_continue.py', '--joint')
    watcher = owned_process(HOST/'runtime/joint-instance/experiments/joint_instance/server_watch.py')
    supervisor = owned_process(LAUNCH, 'supervised.py')
    status = dict(stage='preparing', pid=os.getpid(), authorization=AUTHORIZATION,
                  task_id=base, continuation_id=base+'-continuation-'+args.token,
                  output=str(work), original_lease=active[0]['lease_id'])
    write(OUTPUT/'performance-resume.json', status)
    stopped_watch = stopped_controller = False
    digest = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Maintenance signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        # Training atomically replaces this file every optimizer step. Stop
        # immediately after a completed save, rather than discarding a full step.
        inode = checkpoint.stat().st_ino
        status['stage']='waiting_for_checkpoint'
        write(OUTPUT/'performance-resume.json',status)
        while checkpoint.stat().st_ino == inode:
            if identity(supervisor['pid']) != supervisor:
                raise RuntimeError('Training supervisor exited before the checkpoint boundary')
            time.sleep(.1)
        stop(watcher, signal.SIGTERM); stopped_watch=True; wait_stopped(watcher)
        stop(controller, signal.SIGTERM); stopped_controller=True; wait_stopped(controller)
        # The original supervisor closes its own worker group and ledger lease.
        stop(supervisor, signal.SIGINT); wait_stopped(supervisor)
        if any(a['status']=='running' for a in attempts()):
            raise RuntimeError('Original GPU lease has not closed')
        digest = sha(checkpoint)
        snapshot = work/'checkpoint-original.pt'
        shutil.copy2(checkpoint, snapshot)
        snapshot.chmod(0o444)
        if sha(snapshot)!=digest:
            raise RuntimeError('Snapshot differs')
        status.update(stage='profiling', checkpoint_sha256=digest)
        write(OUTPUT/'performance-resume.json', status)
        write(OUTPUT/'server-status.json', dict(stage='performance_comparison', pid=os.getpid(), updated_at=time.time()))
        job = dict(id='joint-instance-20261015-performance-'+args.token,
            argv=[DEV2_PYTHON, LAUNCH, 'profile_training.py', '--checkpoint', str(snapshot),
                  '--manifest', '/saga-validation/joint-instance/manifest.json', '--output', str(work/'trials'),
                  '--variants', *args.variants, '--scenes', *args.scenes, '--modes', *args.modes,
                  '--profile-index', str(args.profile_index)],
            cwd='/saga-runtime/joint-instance', training_scenes=['scene0191', 'scene0119'],
            purpose=AUTHORIZATION+'; fixed snapshot and training-only diagnostics; no formal optimizer updates',
            required_inputs=[str(snapshot), '/saga-validation/joint-instance/manifest.json'])
        if args.expandable_allocator:
            job['argv'] = ['/usr/bin/env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', *job['argv']]
        plan=work/'job.json'; write(plan,job)
        with (work/'supervisor.log').open('ab') as log:
            result=subprocess.run([str(RUNTIME),'dev2','--gpu','--ledger-write',LAUNCH,'supervised.py','--job',str(plan)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        status['diagnostic_returncode']=result.returncode
        if result.returncode:
            status['diagnostic_error']='Inspect preserved supervisor logs; resume original training unchanged'
    except BaseException as error:
        status['maintenance_error']=f'{type(error).__name__}: {error}'
        raise
    finally:
        if stopped_controller:
            if digest is not None and sha(checkpoint)!=digest:
                status['stage']='needs_attention_checkpoint_changed'
                write(OUTPUT/'performance-resume.json',status)
                raise RuntimeError('Formal checkpoint changed during isolated trials')
            status['stage']='resume_ready'
            write(OUTPUT/'performance-resume.json',status)
            pid=launch_background(Path(__file__).with_name('server_continue.py'),OUTPUT/'server-controller.log')
            status['resumed_controller_pid']=pid
            write(OUTPUT/'performance-resume.json',status)
            # A new controller waits for any remaining supervised diagnostic
            # lease; it cannot start a duplicate worker. Let it publish its PID
            # before the watcher follows it.
            while identity(pid) is not None:
                if json.loads((OUTPUT/'server-status.json').read_text()).get('pid') == pid:
                    break
                time.sleep(.2)
        if stopped_watch:
            launch_background(Path(__file__).with_name('server_watch.py'),OUTPUT/'server-watch.log')
        write(work/'maintenance.json',status)
        print(json.dumps(status),flush=True)


if __name__ == '__main__':
    main()
