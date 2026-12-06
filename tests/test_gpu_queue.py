"""Scheduling rules of tools/gpu_queue.py with fake jobs and a fake VRAM reading."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gpu_queue  # noqa: E402


def job(name, tmp, code=0, sleep=0.0, **extra):
    marker = tmp / f"{name}.done"
    script = (f"import time,sys,pathlib; time.sleep({sleep}); "
              f"pathlib.Path({str(tmp / 'order.txt')!r}).open('a').write({name!r}+'\\n'); "
              f"sys.exit({code}) if {code} else pathlib.Path({str(marker)!r}).touch()")
    return {"name": name, "cmd": [sys.executable, "-c", script], "done_when": str(marker),
            **extra}


def run(queue, limit=200):
    for _ in range(limit):
        if not queue.step():
            return queue.state
        time.sleep(0.05)
    raise AssertionError("queue did not finish")


def make(tmp, jobs, free=lambda: 50000, **kw):
    params = dict(need=10000, workers=1, settle=0, retries=0, log_dir=tmp,
                  status=tmp / "status.json", free=free)
    params.update(kw)
    queue = gpu_queue.Queue(jobs, **params)
    queue.skip_done()
    return queue


def order(tmp):
    return (tmp / "order.txt").read_text().split()


def test_dependency_waits_and_failure_skips_dependents(tmp_path):
    jobs = [job("a", tmp_path, sleep=0.3), job("b", tmp_path, after=["a"]),
            job("c", tmp_path, code=3), job("d", tmp_path, after=["c"]),
            job("e", tmp_path, after=["d"])]
    state = run(make(tmp_path, jobs, workers=3))
    assert order(tmp_path).index("b") > order(tmp_path).index("a")
    assert sorted(state["completed"]) == ["a", "b"]
    assert [f["name"] for f in state["failed"]] == ["c"]
    assert sorted(s["name"] for s in state["skipped"]) == ["d", "e"]
    assert json.loads((tmp_path / "status.json").read_text())["phase"] == "complete"


def test_vram_gate_and_cpu_jobs(tmp_path):
    jobs = [job("gpu", tmp_path), job("cpu", tmp_path, need_mib=0)]
    queue = make(tmp_path, jobs, free=lambda: 5000)
    for _ in range(20):
        queue.step()
        time.sleep(0.05)
    assert queue.state["completed"] == ["cpu"]  # gpu job still waiting for VRAM
    assert [j["name"] for j in queue.pending] == ["gpu"]


def test_settle_limits_concurrent_gpu_starts(tmp_path):
    jobs = [job("a", tmp_path, sleep=0.5), job("b", tmp_path, sleep=0.5)]
    queue = make(tmp_path, jobs, workers=2, settle=3600)
    queue.step()
    assert list(queue.running) == ["a"]
    for _ in range(3):
        queue.step()
    assert list(queue.running) == ["a"]  # b held back by the settle window
    queue.settle = 0
    run(queue)
    assert order(tmp_path) == ["a", "b"]


def test_retry_then_success_and_done_marker_skip(tmp_path):
    flag = tmp_path / "flag"
    script = (f"import pathlib,sys; f=pathlib.Path({str(flag)!r}); "
              f"sys.exit(1) if not f.exists() and not f.touch() else "
              f"pathlib.Path({str(tmp_path / 'r.done')!r}).touch()")
    jobs = [{"name": "r", "cmd": [sys.executable, "-c", script],
             "done_when": str(tmp_path / "r.done")}]
    state = run(make(tmp_path, jobs, retries=1))
    assert state["completed"] == ["r"] and not state["failed"]
    again = make(tmp_path, jobs)
    assert again.state["completed"] == ["r"] and not again.pending
