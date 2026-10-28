"""This run's unprivileged-worker cleanup on a shared Linux host."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import time

from category_priors.object_verification import supervisor


def _status(pid):
    path = Path("/proc") / str(pid)
    rows = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines()
                if ":" in line)
    return dict(name=rows["Name"].strip(), ppid=int(rows["PPid"]),
                uids=tuple(map(int, rows["Uid"].split())))


def _unrelated_ssh_session(path, row, child, status):
    """Recognize only a new host SSH session whose protected parent is root."""
    if (status["name"] not in {"sshd", "sshd-session"}
            or row["pgid"] == child["pgid"] or row["sid"] == child["sid"]
            or (path / "environ").stat().st_uid != 0):
        return None
    parent = supervisor.process_identity(status["ppid"])
    if parent is None or parent["start_ticks"] <= child["start_ticks"]:
        return None
    parent_status = _status(parent["pid"])
    if (parent_status["uids"] != (0, 0, 0, 0)
            or parent_status["name"] not in {"sshd", "sshd-session"}
            or row["pgid"] != parent["pid"] or row["sid"] != parent["pid"]):
        return None
    ancestor = supervisor.process_identity(parent_status["ppid"])
    if ancestor is None or ancestor["start_ticks"] >= child["start_ticks"]:
        return None
    ancestor_status = _status(ancestor["pid"])
    if ancestor_status["uids"] != (0, 0, 0, 0) or ancestor_status["name"] != "sshd":
        return None
    # Recheck all creation identities before excluding this protected session.
    if not all(supervisor.same_process(value, supervisor.process_identity(value["pid"]))
               for value in (row, parent, ancestor)):
        return None
    return dict(pid=row["pid"], start_ticks=row["start_ticks"],
                parent_pid=parent["pid"], parent_start_ticks=parent["start_ticks"],
                sshd_pid=ancestor["pid"], reason="unrelated_root_created_ssh_session")


def linux_cleanup(child, token, grace):
    """Reuse token/pidfd ownership, considering only this non-elevated user's tasks."""
    uid = os.getuid()
    if uid == 0:
        raise supervisor.RecoveryBlocked("This cleanup is only for the unprivileged study worker")
    excluded = {}
    token_bytes = ("SAGA_OBJECT_LEASE_TOKEN=" + token).encode()

    def owned():
        group = supervisor._linux_members(child, token)
        if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != child["boot_id"]:
            return []
        indexed = {row["pid"]: row for row in group}
        for path in Path("/proc").iterdir():
            if not path.name.isdigit():
                continue
            try:
                row = supervisor.process_identity(int(path.name))
                if (row is None or row["state"] in {"Z", "X"}
                        or row["start_ticks"] < child["start_ticks"]):
                    continue
                status = _status(row["pid"])
                if status["uids"] != (uid, uid, uid, uid):
                    continue
                try:
                    environment = (path / "environ").read_bytes().split(b"\0")
                except PermissionError as exc:
                    latest = supervisor.process_identity(row["pid"])
                    if latest is None or (supervisor.same_process(row, latest)
                                          and latest["state"] in {"Z", "X"}):
                        continue
                    unrelated = _unrelated_ssh_session(path, row, child, status)
                    if unrelated is not None:
                        excluded[row["pid"]] = unrelated
                        continue
                    raise supervisor.RecoveryBlocked(
                        "Cannot inspect a potentially owned same-user process") from exc
                if token_bytes in environment:
                    indexed[row["pid"]] = row
            except (FileNotFoundError, ProcessLookupError):
                continue
        return list(indexed.values())

    def signal_owned(rows, sig):
        for row in rows:
            try:
                if _status(row["pid"])["uids"] != (uid, uid, uid, uid):
                    raise supervisor.RecoveryBlocked("Owned worker UID changed; no signal sent")
                fd = supervisor._pidfd_open(row["pid"])
            except (FileNotFoundError, ProcessLookupError):
                continue
            try:
                latest = supervisor.process_identity(row["pid"])
                if latest is None:
                    continue
                if not supervisor.same_process(row, latest):
                    raise supervisor.RecoveryBlocked("Descendant PID reused; no signal sent")
                supervisor._pidfd_signal(fd, sig)
            except ProcessLookupError:
                pass
            finally:
                os.close(fd)

    known = supervisor._linux_members(child, token)
    if known:
        signal_owned(known, signal.SIGKILL)
    initial = owned()
    stages = ((signal.SIGTERM, grace), (signal.SIGKILL, 3.)) if grace else ((signal.SIGKILL, 3.),)
    for sig, timeout in stages:
        members = owned()
        if not members:
            break
        signal_owned(members, sig)
        deadline = time.monotonic() + timeout
        while owned() and time.monotonic() < deadline:
            if sig == signal.SIGKILL:
                signal_owned(owned(), sig)
            time.sleep(.01)
    if owned():
        raise supervisor.RecoveryBlocked("Owned workers remain; lease stays active")
    return dict(
        terminated_pids=sorted({row["pid"] for row in known + initial}),
        escaped_pids=[row["pid"] for row in initial if row["pgid"] != child["pgid"]],
        cleanup="verified_same_uid_group_and_token_descendants_stopped" if known or initial
                else "already_stopped",
        excluded_ssh_sessions=list(excluded.values()),
    )


def reconcile_this_attempt(ledger, task_id, reason):
    """Use the existing recovery protocol for one explicitly selected study task."""
    from .common import OUTPUT, SCENES

    allowed = {f"观察校正-{stage}-{sid}"
               for stage in ("prepare", "observe") for sid in (*SCENES, "all")}
    active = ledger.status()["active"]
    if (task_id not in allowed or len(active) != 1 or active[0]["task_id"] != task_id
            or Path(active[0]["owner_identity"]["attempt_dir"]).resolve().parent
            != (OUTPUT / "运行").resolve()):
        raise supervisor.RecoveryBlocked("Recovery is limited to the exact observation-study attempt")
    previous = supervisor._stop_linux
    supervisor._stop_linux = linux_cleanup
    try:
        return supervisor.reconcile_abandoned_lease(ledger, reason=reason)
    finally:
        supervisor._stop_linux = previous
