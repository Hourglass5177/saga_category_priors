"""Measure real stage allocations without changing predictions or CUDA settings."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from .common import OUTPUT, write


def oom_required_mib(record):
    """An allocation failure supplies a lower bound, not a new model setting."""
    message = record.get('error', '')
    if 'cuda out of memory' not in message.lower():
        return None
    match = re.search(r'Tried to allocate ([0-9.]+) (KiB|MiB|GiB)', message)
    if not match:
        return None
    requested = float(match[1]) * {'KiB': 1/1024, 'MiB': 1, 'GiB': 1024}[match[2]]
    allocated = record.get('peak_allocated_mib', 0)
    if allocated <= 0:
        return None
    # Cached blocks can be reclaimed. Count live tensors, the failed allocation,
    # measured CUDA overhead (512 MiB fallback in PID-namespaced containers),
    # and 128 MiB for bookkeeping, rather than treating the whole cache as live.
    return math.ceil((allocated + requested + record.get('non_torch_mib', 512) + 128) / 64) * 64


@contextmanager
def profile_memory(stage):
    import torch
    began = time.time()
    path = OUTPUT / 'memory' / stage / f'{int(began * 1000)}-{os.getpid()}.json'
    record = dict(stage=stage, pid=os.getpid(), started_at=began, status='running',
                  peak_allocated_mib=0., peak_reserved_mib=0., non_torch_mib=512.,
                  scope='Actual stage workload; no model, prompt or inference setting changes.')
    stopped = threading.Event()

    def snapshot():
        if torch.cuda.is_initialized():
            record['peak_allocated_mib'] = max(record['peak_allocated_mib'], torch.cuda.max_memory_allocated()/1024**2)
            record['peak_reserved_mib'] = max(record['peak_reserved_mib'], torch.cuda.max_memory_reserved()/1024**2)
            record['allocated_mib'] = torch.cuda.memory_allocated()/1024**2
            record['reserved_mib'] = torch.cuda.memory_reserved()/1024**2
            query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
            own = next((float(line.split(',')[1]) for line in query.stdout.splitlines()
                        if line.split(',')[0].strip() == str(os.getpid())), None)
            if own is not None:
                record['peak_process_mib'] = max(record.get('peak_process_mib', 0), own)
                record['non_torch_mib'] = max(record['non_torch_mib'], own-record['reserved_mib'])
        record['updated_at'] = time.time()
        write(path, record)

    def monitor():
        while not stopped.wait(10):
            try:
                snapshot()
            except Exception as error:
                # Monitoring cannot turn a successful scientific operation into
                # a failed prediction. The final synchronous read tries again.
                record['monitor_error'] = type(error).__name__ + ': ' + str(error)

    write(path, record)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    except BaseException as error:
        record['status'] = 'failed'
        record['error'] = type(error).__name__ + ': ' + str(error)
        raise
    else:
        record['status'] = 'complete'
    finally:
        stopped.set()
        thread.join(timeout=6)
        try:
            snapshot()
        except Exception as error:
            record['monitor_error'] = type(error).__name__ + ': ' + str(error)
        record['finished_at'] = time.time()
        required = oom_required_mib(record)
        if required is not None:
            record['status'] = 'cuda_oom'
            record['required_free_mib_from_failure'] = required
        write(path, record)


def latest_failure(stage, started_at):
    paths = sorted((OUTPUT / 'memory' / stage).glob('*.json'))
    for path in reversed(paths):
        record = json.loads(path.read_text())
        if record.get('started_at', 0) >= started_at and record.get('status') == 'cuda_oom':
            return record, path
    return None, None
