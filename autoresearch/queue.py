"""Durable, serialized experiments against detached Git commits.

The 95% two-sided paired interval uses log(baseline / candidate) and Student's
t critical values rounded UP to three decimals. Degrees of freedom above 30
use the df=30 value, not a normal approximation, conservatively widening the
interval. An interval entirely inside +/-log1p(minimum_effect) AND spanning zero
is negligible. Any interval entirely above zero establishes an improvement;
minimum_effect is an equivalence/detection band, never an acceptance threshold.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Mapping


GLOBAL_LOCK_PATH = Path.home() / ".omp" / "locks" / "rl-robot-training.lock"
TRUSTED_ROOT = Path(__file__).resolve().parents[1]
_FIXED_WORKLOAD = {
    "seed": 42, "grid_width": 8, "grid_height": 8, "batch_size": 8,
    "episode_length": 256, "simulator_precision": "fp32",
    "mixed_precision_training": False, "learning_rate": 0.0003,
    "gamma": 0.99, "device": "METAL",
}
_DEFAULTS = {**_FIXED_WORKLOAD, "warmup_batches": 2, "measured_batches": 1,
             "max_measured_batches": 12, "pairs": 5, "minimum_effect": 0.03,
             "plateau_window": 8, "timeout_seconds": 3600}
_T_CRITICAL = (0, 12.707, 4.303, 3.183, 2.777, 2.571, 2.447, 2.365, 2.307,
               2.263, 2.229, 2.201, 2.179, 2.161, 2.145, 2.132, 2.120, 2.110,
               2.102, 2.094, 2.086, 2.080, 2.075, 2.069, 2.064, 2.060, 2.056,
               2.052, 2.049, 2.046, 2.043)


class QueueError(RuntimeError):
    pass


class QueueStopped(QueueError):
    pass


class ChildFailure(QueueError):
    def __init__(self, message, *, command, returncode=None, timed_out=False, cancelled=False):
        super().__init__(message)
        self.command = list(command)
        self.returncode = returncode
        self.timed_out = timed_out
        self.cancelled = cancelled


_ORIGINAL_POPEN = subprocess.Popen


if sys.platform == "darwin":
    class _BsdInfo(ctypes.Structure):
        # sys/proc_info.h proc_bsdinfo; MAXCOMLEN=16, PROC_PIDTBSDINFO=3.
        _fields_ = [(name, ctypes.c_uint32) for name in (
            "flags", "status", "exit_status", "pid", "ppid", "uid", "gid",
            "ruid", "rgid", "saved_uid", "saved_gid", "reserved")]
        _fields_ += [("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32)]
        _fields_ += [(name, ctypes.c_uint32) for name in (
            "files", "pgid", "job_control", "tty_device", "tty_pgid")]
        _fields_ += [("nice", ctypes.c_int32), ("start_seconds", ctypes.c_uint64),
                    ("start_microseconds", ctypes.c_uint64)]

    _PROC_INFO = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
    _PROC_INFO.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                          ctypes.c_void_p, ctypes.c_int]
    _PROC_INFO.restype = ctypes.c_int


def _process_snapshot(pid):
    # Executable/comm can change during exec (including venv symlink launches).
    # Kernel birth identity stays stable and guards against PID reuse.
    if sys.platform == "darwin":
        info = _BsdInfo()
        count = _PROC_INFO(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))
        if count == 0:
            return None
        if count != ctypes.sizeof(info):
            raise QueueError("Cannot read complete kernel process identity")
        return {"identity": f"{info.start_seconds}:{info.start_microseconds}",
                "running": info.status != 5}  # SZOMB
    process = _ORIGINAL_POPEN(
        ["ps", "-p", str(pid), "-o", "lstart=", "-o", "stat="],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        text, _ = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise QueueError("Cannot inspect child process identity")
    fields = text.strip().split()
    if process.returncode or len(fields) != 6:
        return None
    return {"identity": " ".join(fields[:5]),
            "running": not fields[5].startswith("Z")}


def _register_process(registry, pid):
    snapshot = _process_snapshot(pid)
    if snapshot is None:
        return
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    record = {"pid": pid, "pgid": pgid, "identity": snapshot["identity"]}
    descriptor = os.open(registry, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(descriptor, (json.dumps(record) + "\n").encode())
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _terminate_registry(registry):
    try:
        text = Path(registry).read_text()
    except FileNotFoundError:
        return
    records = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
            snapshot = _process_snapshot(record["pid"])
            if snapshot and snapshot["running"] and snapshot["identity"] == record["identity"]:
                records.append(record)
        except (ValueError, KeyError, TypeError):
            # A crash during append may leave a final incomplete record. Its
            # inherited lock remains held, failing closed rather than overlapping.
            continue
    groups = set()
    for record in records:
        try:
            actual_group = os.getpgid(record["pid"])
            if actual_group == record["pgid"] and actual_group != os.getpgrp():
                if actual_group not in groups:
                    os.killpg(actual_group, signal.SIGKILL)
                    groups.add(actual_group)
            else:
                os.kill(record["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    while records:
        records = [record for record in records
                   if (snapshot := _process_snapshot(record["pid"])) is not None
                   and snapshot["running"] and snapshot["identity"] == record["identity"]]
        if records and time.monotonic() >= deadline:
            raise QueueError("Killed descendant has not exited; inherited GPU lock remains held")
        if records:
            time.sleep(0.02)


def _install_child_tracking(lock_fd, registry):
    """Trusted regression/benchmark bootstrap, including asyncio Popen calls."""
    class TrackedPopen(_ORIGINAL_POPEN):
        def __init__(self, *args, **kwargs):
            kwargs["pass_fds"] = tuple(set(kwargs.get("pass_fds", ())) | {lock_fd})
            if kwargs.get("env") is not None:
                kwargs["env"] = dict(kwargs["env"])
                # Preserve an explicitly supplied inner queue's ownership while
                # still inheriting this outer regression supervisor's fd.
                kwargs["env"].setdefault("RL_ROBOT_GPU_LOCK_FD", str(lock_fd))
                kwargs["env"].setdefault("RL_ROBOT_CHILD_REGISTRY", str(registry))
            super().__init__(*args, **kwargs)
            _register_process(registry, self.pid)
    subprocess.Popen = TrackedPopen


def _tracking_entry():
    # Loading by absolute path avoids importing candidate-controlled tooling.
    return ("import os,runpy; runpy.run_path(" + repr(str(Path(__file__).resolve())) +
            ")['_install_child_tracking'](int(os.environ['RL_ROBOT_GPU_LOCK_FD']),"
            "os.environ['RL_ROBOT_CHILD_REGISTRY']); ")


@contextlib.contextmanager
def gpu_lock(path=None):
    """Hold the machine-wide GPU lock; yield its inheritable child descriptor.

    A benchmark/test child also inherits this descriptor, so an abruptly killed
    controller does not release the lock while that child is still executing.
    Callers must kill and wait for their process groups before releasing it.
    The optional path is for isolated tests, never a per-experiment config knob.
    """
    location = Path(path) if path is not None else GLOBAL_LOCK_PATH
    location.parent.mkdir(parents=True, exist_ok=True)
    with location.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        # Closing, rather than explicitly unlocking, keeps an inherited child's
        # open-file lock alive if cleanup is interrupted or the worker crashes.
        yield handle.fileno()


def paired_comparison(baseline, candidate, minimum_effect=0.03):
    """Compare independent paired-run medians, never individual batch samples."""
    if len(baseline) != len(candidate) or len(baseline) < 2:
        raise ValueError("At least two equally sized timing pairs are required")
    if not math.isfinite(minimum_effect) or not 0 < minimum_effect < 1:
        raise ValueError("minimum_effect must be finite and between zero and one")
    if any(not math.isfinite(value) or value <= 0 for value in [*baseline, *candidate]):
        raise ValueError("Timing observations must be positive and finite")
    observations = [math.log(before) - math.log(after) for before, after in zip(baseline, candidate)]
    mean = statistics.mean(observations)
    df = len(observations) - 1
    critical = _T_CRITICAL[min(df, 30)]
    half_width = critical * statistics.stdev(observations) / math.sqrt(len(observations))
    low, high = mean - half_width, mean + half_width
    threshold = math.log1p(minimum_effect)
    if low > 0:
        verdict = "improvement"
    elif high < 0:
        verdict = "negative"
    elif low >= -threshold and high <= threshold:
        verdict = "negligible"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "method": "paired log-speedup, two-sided 95% Student t; critical rounded up, df capped at 30",
        "pairs": len(observations), "degrees_of_freedom": df, "t_critical": critical,
        "confidence": 0.95, "minimum_effect": minimum_effect,
        "log_speedups": observations, "mean_log_speedup": mean,
        "log_speedup_ci": [low, high],
        "relative_speedup": math.expm1(mean),
        "speedup_ci": [math.expm1(low), math.expm1(high)],
        "plateau_eligible": verdict in ("negative", "negligible"),
    }


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _load_config(config):
    if config is None:
        config = TRUSTED_ROOT / "autoresearch" / "config.json"
    if not isinstance(config, Mapping):
        with Path(config).open() as handle:
            config = json.load(handle)
    result = {**_DEFAULTS, **dict(config)}
    for name, expected in _FIXED_WORKLOAD.items():
        if result[name] != expected or type(result[name]) is not type(expected):
            raise ValueError(f"Fixed production workload forbids changing {name}: {result[name]!r}")
    for name in ("warmup_batches", "measured_batches", "max_measured_batches", "pairs"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if result["warmup_batches"] != 2 or result["measured_batches"] != 1 or result["pairs"] < 5:
        raise ValueError("Production requires two warmups, one initial measurement and at least five pairs")
    if not result["measured_batches"] <= result["max_measured_batches"] <= 12:
        raise ValueError("max_measured_batches must be between one and twelve")
    for name in ("minimum_effect", "timeout_seconds"):
        if not isinstance(result[name], (int, float)) or not math.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if result["minimum_effect"] >= 1:
        raise ValueError("minimum_effect must be less than one")
    # Fail at submission/init rather than halfway through report persistence.
    json.dumps(result, allow_nan=False)
    return result


class Queue:
    def __init__(self, root, state=None, config=None):
        self.root = Path(root).resolve()
        self.state = Path(state).resolve() if state is not None else self.root / "autoresearch" / "results"
        self.config = _load_config(config)
        self.state.mkdir(parents=True, exist_ok=True)
        self.database = self.state / "queue.sqlite3"
        self._lock_fd = None
        self.progress = None
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS control (
                    id INTEGER PRIMARY KEY CHECK(id = 1), stopped INTEGER NOT NULL,
                    reason TEXT, updated REAL NOT NULL
                );
                INSERT OR IGNORE INTO control VALUES (1, 0, NULL, 0);
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_revision TEXT NOT NULL, baseline_revision TEXT NOT NULL,
                    hypothesis TEXT NOT NULL, config_json TEXT NOT NULL,
                    status TEXT NOT NULL, submitted REAL NOT NULL, started REAL, finished REAL,
                    worker_pid INTEGER, worker_identity TEXT,
                    child_pid INTEGER, child_identity TEXT, result_json TEXT
                );
                CREATE INDEX IF NOT EXISTS experiments_fifo ON experiments(status, id);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(experiments)")}
            for name in ("worker_identity", "child_identity"):
                if name not in columns:
                    db.execute(f"ALTER TABLE experiments ADD COLUMN {name} TEXT")

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return contextlib.closing(db)

    def _git(self, *arguments):
        process = subprocess.run(["git", "-C", str(self.root), *arguments],
                                 capture_output=True, text=True, check=False)
        if process.returncode:
            raise QueueError(process.stderr.strip() or f"git exited {process.returncode}")
        return process.stdout.strip()

    def _pin(self, revision):
        if not isinstance(revision, str) or not revision:
            raise ValueError("A local branch or full immutable Git commit is required")
        if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision):
            value = revision.lower()
        else:
            ref = revision if revision.startswith("refs/heads/") else "refs/heads/" + revision
            self._git("check-ref-format", ref)
            value = self._git("show-ref", "--verify", "--hash", ref)
        commit = self._git("rev-parse", "--verify", value + "^{commit}")
        if commit != value:
            raise QueueError("Revision must point directly to a commit, not a tag")
        return commit

    def submit(self, candidate_revision, baseline_revision, hypothesis):
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError("An explicit experiment hypothesis is required")
        candidate, baseline = self._pin(candidate_revision), self._pin(baseline_revision)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            control = db.execute("SELECT * FROM control WHERE id=1").fetchone()
            if control["stopped"]:
                db.rollback()
                raise QueueStopped(control["reason"] or "Controller is stopped")
            cursor = db.execute(
                "INSERT INTO experiments(candidate_revision,baseline_revision,hypothesis,config_json,status,submitted) "
                "VALUES(?,?,?,?, 'queued', ?)",
                (candidate, baseline, hypothesis.strip(), json.dumps(self.config, allow_nan=False), time.time()))
            db.commit()
            return cursor.lastrowid

    def status(self):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM experiments ORDER BY id").fetchall()
        output = []
        for row in rows:
            item = dict(row)
            item["config"] = json.loads(item.pop("config_json"))
            encoded = item.pop("result_json")
            item["result"] = json.loads(encoded) if encoded else None
            output.append(item)
        return output

    def result(self, experiment_id):
        """Return a durable terminal result, or None for an unknown/pending job."""
        with self._connect() as db:
            row = db.execute("SELECT result_json FROM experiments WHERE id=?", (experiment_id,)).fetchone()
        return json.loads(row[0]) if row is not None and row[0] else None

    def _stopped(self):
        with self._connect() as db:
            row = db.execute("SELECT stopped,reason FROM control WHERE id=1").fetchone()
        return row["reason"] or "Controller stopped" if row["stopped"] else None

    def stop(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A stop reason is required")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE control SET stopped=1,reason=?,updated=? WHERE id=1", (reason, time.time()))
            rows = db.execute("SELECT * FROM experiments WHERE status='queued' ORDER BY id").fetchall()
            for row in rows:
                result = self._base_result(row)
                result.update(status="cancelled", verdict="cancelled", result_status="cancelled", error=reason)
                db.execute("UPDATE experiments SET status='cancelled',finished=?,result_json=? WHERE id=?",
                           (time.time(), json.dumps(result, allow_nan=False), row["id"]))
            db.commit()
        # Active work is not relabeled until its child has been killed and waited
        # by its owner, with the GPU lock still held. Stop never starts a worker.
        for row in rows:
            self._save_result(self._base_result(row) | {
                "status": "cancelled", "verdict": "cancelled", "result_status": "cancelled", "error": reason})
        return {"stopped": True, "reason": reason, "cancelled": [row["id"] for row in rows]}

    def _directory(self, experiment_id):
        return self.state / "experiments" / f"{experiment_id:06d}"

    def _base_result(self, row):
        return {"schema_version": 1, "id": row["id"], "candidate_revision": row["candidate_revision"],
                "baseline_revision": row["baseline_revision"], "hypothesis": row["hypothesis"],
                "config": json.loads(row["config_json"]), "status": "running", "verdict": "pending",
                "result_status": "pending", "plateau_eligible": False, "promotion_eligible": False,
                "report_path": str(self._directory(row["id"]) / "report.md"),
                "result_path": str(self._directory(row["id"]) / "result.json"),
                "timings": [], "tests": {}, "checks": {}}

    def _save_result(self, result):
        directory = self._directory(result["id"])
        _atomic_json(directory / "result.json", result)
        _atomic_json(directory / "timings.json", result.get("timings", []))
        comparison = result.get("comparison", {})
        lines = [f"# Experiment {result['id']}", "", f"- Status: {result['status']}",
                 f"- Verdict: {result['verdict']}", f"- Candidate: `{result['candidate_revision']}`",
                 f"- Baseline: `{result['baseline_revision']}`", "", "## Hypothesis", "", result["hypothesis"], ""]
        if comparison:
            lines += ["## Paired comparison", "", f"- Method: {comparison['method']}",
                      f"- Pairs: {comparison['pairs']}",
                      f"- Relative speedup: {comparison['relative_speedup']:.4%}",
                      f"- 95% relative-speedup CI: {comparison['speedup_ci']}",
                      f"- Minimum effect: {comparison['minimum_effect']:.2%}", ""]
        if result.get("error"):
            lines += ["## Failure / interruption", "", result["error"], ""]
        lines += ["## Evidence", "", "See result.json, timings.json and logs/ for all observed evidence.",
                  "Existing tests are immutable; new tests require coordinator pre-review. No automatic approval is implied.",
                  "Capture evidence is recorded independently; timings do not establish full-batch capture.",
                  "Inconclusive or interrupted results never count toward a plateau.", ""]
        (directory / "report.md").write_text("\n".join(lines))
        logs = directory / "logs"
        logs.mkdir(exist_ok=True)
        (logs / "lifecycle.log").write_text(
            f"status={result['status']} verdict={result['verdict']}\n" + (result.get("error", "") + "\n"))

    def _finish(self, row, result):
        self._save_result(result)
        with self._connect() as db:
            db.execute("UPDATE experiments SET status=?,finished=?,worker_pid=NULL,worker_identity=NULL,child_pid=NULL,child_identity=NULL,result_json=? WHERE id=?",
                       (result["status"], time.time(), json.dumps(result, allow_nan=False), row["id"]))
        return result

    def _reap_orphans(self):
        # A dead worker's detached test children can still own the inherited
        # flock. Reap those identities before acquisition, never a live owner.
        with self._connect() as db:
            rows = db.execute("SELECT * FROM experiments WHERE status='running'").fetchall()
        for row in rows:
            owner = _process_snapshot(row["worker_pid"]) if row["worker_pid"] else None
            if owner and owner["running"] and (not row["worker_identity"] or owner["identity"] == row["worker_identity"]):
                continue
            for registry in (self._directory(row["id"]) / "logs").glob("*.children.jsonl"):
                _terminate_registry(registry)
            if row["child_pid"] and row["child_identity"]:
                child = _process_snapshot(row["child_pid"])
                if child and child["running"] and child["identity"] == row["child_identity"]:
                    try:
                        os.killpg(row["child_pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def _recover(self):
        # This method is called ONLY under the machine lock. An inherited lock
        # prevents reclaiming a row while the previous benchmark/test is alive.
        with self._connect() as db:
            abandoned = db.execute("SELECT * FROM experiments WHERE status='running' ORDER BY id").fetchall()
        for row in abandoned:
            path = self._directory(row["id"]) / "result.json"
            try:
                result = json.loads(path.read_text())
            except (OSError, ValueError):
                result = self._base_result(row)
            result.update(status="failed", verdict="interrupted", result_status="interrupted",
                          plateau_eligible=False, promotion_eligible=False,
                          error="Previous worker exited before completing this experiment; partial evidence retained")
            self._cleanup_worktrees(row["id"], result)
            self._finish(row, result)

    def _claim(self):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT stopped FROM control WHERE id=1").fetchone()[0]:
                db.rollback()
                return None
            row = db.execute("SELECT * FROM experiments WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
            if row is not None:
                worker = _process_snapshot(os.getpid())
                db.execute("UPDATE experiments SET status='running',started=?,worker_pid=?,worker_identity=? WHERE id=?",
                           (time.time(), os.getpid(), worker["identity"], row["id"]))
            db.commit()
            return row

    def _set_child(self, experiment_id, pid):
        snapshot = _process_snapshot(pid) if pid is not None else None
        identity = snapshot["identity"] if snapshot else None
        with self._connect() as db:
            db.execute("UPDATE experiments SET child_pid=?,child_identity=? WHERE id=?", (pid, identity, experiment_id))

    def _run_process(self, command, cwd, log, timeout, experiment_id):
        """Execute a process group, killing and waiting before any lock release."""
        reason = self._stopped()
        if reason:
            raise ChildFailure(reason, command=command, cancelled=True)
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        registry = log.with_suffix(".children.jsonl")
        env = dict(os.environ, JIT="2", JITBEAM="2", PYTHONUNBUFFERED="1")
        env.pop("PYTHONPATH", None)
        env["RL_ROBOT_CHILD_REGISTRY"] = str(registry)
        inherited = (self._lock_fd,) if self._lock_fd is not None else ()
        if self._lock_fd is not None:
            env["RL_ROBOT_GPU_LOCK_FD"] = str(self._lock_fd)
        else:
            env.pop("RL_ROBOT_GPU_LOCK_FD", None)
        operation = (self.progress.operation(f"experiment {experiment_id}: {log.stem}", log=log)
                     if self.progress else contextlib.nullcontext())
        with operation as progress, log.open("wb") as handle:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=inherited)
            try:
                if progress:
                    progress.update(pid=process.pid)
                self._set_child(experiment_id, process.pid)
                _register_process(registry, process.pid)
                deadline = time.monotonic() + timeout
                while True:
                    reason = self._stopped()
                    if reason:
                        raise ChildFailure(reason, command=command, cancelled=True)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ChildFailure(f"Child timed out after {timeout:g}s", command=command, timed_out=True)
                    try:
                        returncode = process.wait(timeout=min(0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if returncode:
                    raise ChildFailure(f"Child exited with status {returncode}; see {log.name}",
                                       command=command, returncode=returncode)
                return {"command": list(command), "returncode": returncode, "log": str(log)}
            finally:
                # Kill the whole group even if its leader exited: no test-spawned
                # training process may survive and overlap the next experiment.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                _terminate_registry(registry)
                self._set_child(experiment_id, None)

    def _worktrees(self, row):
        directory = self.state / "worktrees"
        directory.mkdir(parents=True, exist_ok=True)
        paths = {}
        for role in ("baseline", "candidate"):
            path = directory / f"{row['id']:06d}-{role}"
            self._git("worktree", "add", "--detach", str(path), row[f"{role}_revision"])
            paths[role] = path
        return paths

    def _cleanup_worktrees(self, experiment_id, result):
        failures = []
        for role in ("baseline", "candidate"):
            path = self.state / "worktrees" / f"{experiment_id:06d}-{role}"
            if path.exists():
                try:
                    self._git("worktree", "remove", "--force", str(path))
                except QueueError as error:
                    failures.append(str(error))
        if failures:
            result["worktree_cleanup_errors"] = failures

    def _check_output(self, output, reference, config):
        if output.get("status") != "ok" or output.get("smoke"):
            raise QueueError("Benchmark did not return valid production-workload metrics")
        workload = output.get("workload", {})
        for name, expected in _FIXED_WORKLOAD.items():
            if workload.get(name) != expected or type(workload.get(name)) is not type(expected):
                raise QueueError(f"Benchmark changed fixed workload field {name}")
        if workload.get("observation_shape") != [1, 64, 64]:
            raise QueueError("Observation resolution/layout changed")
        signature = output.get("model_signature")
        if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
            raise QueueError("Missing or invalid model signature")
        if reference is not None:
            if signature != reference["model_signature"] or output.get("model_structure") != reference.get("model_structure"):
                raise QueueError("Candidate architecture/model signature differs from baseline")
            if workload != reference["workload"]:
                raise QueueError("Baseline/candidate workloads differ")
        if output.get("jit") != {"JIT": 2, "JITBEAM": 2}:
            raise QueueError("Benchmark JIT/JITBEAM settings changed")
        metrics = output.get("metrics", {})
        batches = metrics.get("batches")
        if not metrics.get("finite") or not metrics.get("range_valid") or not isinstance(batches, list) or not batches:
            raise QueueError("Benchmark metrics are absent, non-finite or outside valid ranges")
        names = metrics.get("names")
        if not isinstance(names, list) or not names:
            raise QueueError("Benchmark metric names are absent")
        for batch in batches:
            if not isinstance(batch, list) or len(batch) != len(names) or any(
                    isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) for value in batch):
                raise QueueError("Benchmark contains non-finite or malformed metrics")
        timing = output.get("timings", {})
        seconds = timing.get("batch_seconds")
        if not isinstance(seconds, list) or not config["measured_batches"] <= len(seconds) <= config["max_measured_batches"]:
            raise QueueError("Benchmark timing batch count violates the measurement configuration")
        if len(batches) != len(seconds):
            raise QueueError("Benchmark metrics do not cover every measured batch")
        if any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0 for value in seconds):
            raise QueueError("Benchmark contains non-positive or non-finite timings")
        median = timing.get("median_seconds")
        if not isinstance(median, (float, int)) or not math.isfinite(median) or median <= 0:
            raise QueueError("Benchmark median is not positive and finite")
        if not math.isclose(median, statistics.median(seconds), rel_tol=1e-9, abs_tol=1e-12):
            raise QueueError("Benchmark median disagrees with its batch observations")
        return median

    def _execute(self, row, result):
        directory = self._directory(row["id"])
        config = result["config"]
        config_path = directory / "config.json"
        _atomic_json(config_path, config)
        changes = self._git("diff", "--name-status", row["baseline_revision"], row["candidate_revision"], "--", "tests")
        changed = changes.splitlines() if changes else []
        added = [line.split("\t", 1)[1] for line in changed if line.startswith("A\t")
                 and re.fullmatch(r"tests/test_[A-Za-z0-9_]+\.py", line.split("\t", 1)[1])]
        forbidden = [line for line in changed if not line.startswith("A\t") or line.split("\t", 1)[1] not in added]
        result["tests"].update(changed_files=changed, added_tests=added, forbidden_changes=forbidden,
                               coordinator_review_required=bool(added),
                               policy="Existing baseline tests are immutable; new test_*.py files require coordinator pre-review")
        (directory / "logs").mkdir(parents=True, exist_ok=True)
        (directory / "logs" / "test-tree-diff.log").write_text(changes + "\n")
        if forbidden:
            raise QueueError("Candidate modifies/deletes baseline tests or adds unsupported test files; explicit coordinator approval required")
        trees = self._worktrees(row)
        test_entry = (
            _tracking_entry() +
            "import sys,unittest; "
            "sys.path.insert(0,sys.argv[1]); "
            "unittest.main(module=None,argv=['unittest','discover','-s','tests','-v'])"
        )
        tests = [sys.executable, "-I", "-c", test_entry, str(trees["candidate"])]
        result["tests"]["regression"] = self._run_process(tests, trees["candidate"],
            directory / "logs" / "regression.log", config["timeout_seconds"], row["id"])
        result["tests"]["passed"] = True
        self._save_result(result)
        # Import only the trusted autoresearch package before adding the detached
        # candidate path. Its package __path__ pins benchmark.py to trusted code;
        # train/sim are subsequently imported from this run's detached worktree.
        benchmark_entry = (
            _tracking_entry() +
            "import sys,runpy; trusted=sys.argv.pop(1); candidate=sys.argv.pop(1); "
            "sys.path.insert(0,trusted); import autoresearch; sys.path.pop(0); "
            "sys.path.insert(0,candidate); "
            "runpy.run_module('autoresearch.benchmark',run_name='__main__')"
        )
        reference = None
        baseline, candidate = [], []
        for index in range(config["pairs"]):
            order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
            for role in order:
                stem = f"pair-{index + 1:02d}-{role}"
                output_path = directory / (stem + ".json")
                command = [sys.executable, "-I", "-c", benchmark_entry, str(TRUSTED_ROOT), str(trees[role]),
                           "--config", str(config_path), "--output", str(output_path)]
                execution = self._run_process(command, trees[role], directory / "logs" / (stem + ".log"),
                                              config["timeout_seconds"], row["id"])
                try:
                    output = json.loads(output_path.read_text())
                    json.dumps(output, allow_nan=False)
                except (OSError, ValueError) as error:
                    raise QueueError(f"Cannot read benchmark JSON {output_path.name}: {error}") from error
                observation = {"pair": index + 1, "role": role, "order": list(order),
                               "output": output, "execution": execution}
                result["timings"].append(observation)
                self._save_result(result)  # Preserve invalid output as evidence too.
                median = self._check_output(output, reference, config)
                if reference is None:
                    reference = output
                (baseline if role == "baseline" else candidate).append(median)
        comparison = paired_comparison(baseline, candidate, config["minimum_effect"])
        stable = all(item["output"]["timings"].get("stable") is True for item in result["timings"])
        if not stable:
            comparison.update(verdict="inconclusive", plateau_eligible=False,
                              stability_reason="One or more benchmarks exhausted adaptive timing without stable measurements")
        captures = {role: all(item["output"].get("capture_evidence", {}).get("full_batch_capture_verified") is True
                              for item in result["timings"] if item["role"] == role)
                    for role in ("baseline", "candidate")}
        capture = captures["candidate"]
        gpu_runs = {role: [item["output"].get("gpu_utilization", {}) for item in result["timings"]
                           if item["role"] == role] for role in ("baseline", "candidate")}
        gpu = {"status": "unavailable", "metric": "active_residency_percent_not_occupancy", "runs": gpu_runs,
               "reason": "Every paired run needs finite measured GPU active-residency samples"}
        def measured(run):
            samples = run.get("samples")
            mean = run.get("mean_active_percent")
            return (run.get("status") == "measured" and isinstance(samples, list) and bool(samples)
                    and all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100 for value in samples)
                    and type(mean) in (int, float) and math.isfinite(mean) and 0 <= mean <= 100
                    and math.isclose(mean, statistics.mean(samples), rel_tol=1e-9, abs_tol=1e-9))
        if all(measured(run) for runs in gpu_runs.values() for run in runs):
            baseline_gpu = [run["mean_active_percent"] for run in gpu_runs["baseline"]]
            candidate_gpu = [run["mean_active_percent"] for run in gpu_runs["candidate"]]
            differences = [after - before for before, after in zip(baseline_gpu, candidate_gpu)]
            mean_difference = statistics.mean(differences)
            half_width = _T_CRITICAL[min(len(differences) - 1, 30)] * statistics.stdev(differences) / math.sqrt(len(differences))
            gpu.update(status="measured", reason=None,
                       samples=[sample for run in gpu_runs["candidate"] for sample in run["samples"]],
                       mean_active_percent=statistics.mean(candidate_gpu),
                       baseline_mean_active_percent=statistics.mean(baseline_gpu),
                       candidate_mean_active_percent=statistics.mean(candidate_gpu),
                       paired_differences=differences, mean_difference=mean_difference,
                       lower_difference=mean_difference - half_width, upper_difference=mean_difference + half_width,
                       confidence=0.95, method="paired percentage-point difference; conservative two-sided 95% Student t",
                       source="powermetrics GPU active residency (not occupancy)")
        result.update(status="completed", verdict=comparison["verdict"], result_status=comparison["verdict"],
                      comparison=comparison, method=comparison["method"], ci=comparison["speedup_ci"],
                      plateau_eligible=comparison["plateau_eligible"],
                      promotion_eligible=comparison["verdict"] == "improvement" and capture,
                      capture_evidence={"full_batch_capture_verified": capture,
                                        "baseline_full_batch_capture_verified": captures["baseline"],
                                        "status": "verified" if capture else "unverified; see individual runs"})
        result.update(speedup=math.exp(comparison["mean_log_speedup"]),
                      stats={"lower": math.exp(comparison["log_speedup_ci"][0]),
                             "upper": math.exp(comparison["log_speedup_ci"][1]),
                             "confidence": comparison["confidence"], "method": comparison["method"]},
                      gpu_utilization=gpu)
        result["checks"].update(identical_model_signatures=True, identical_workload=True, finite_metrics=True,
                                stable_timings=stable, baseline_tests_unchanged=True)

    def run_one(self):
        self._reap_orphans()
        if self.progress:
            self.progress.event("Waiting for exclusive training/GPU lock")
        with gpu_lock() as lock_fd:
            self._lock_fd = lock_fd
            if self.progress:
                self.progress.event("Acquired exclusive training/GPU lock")
            try:
                self._recover()
                row = self._claim()
                if row is None:
                    return None
                result = self._base_result(row)
                self._save_result(result)
                interrupted = None
                try:
                    self._execute(row, result)
                    reason = self._stopped()
                    if reason:
                        result.update(status="cancelled", verdict="cancelled", result_status="cancelled", error=reason,
                                      plateau_eligible=False, promotion_eligible=False)
                except BaseException as error:
                    cancelled = isinstance(error, ChildFailure) and error.cancelled
                    verdict = "cancelled" if cancelled else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    result.update(status="cancelled" if cancelled else "failed", verdict=verdict, result_status=verdict,
                                  error=str(error) or type(error).__name__, plateau_eligible=False, promotion_eligible=False)
                    if isinstance(error, ChildFailure):
                        result["child_failure"] = {"command": error.command, "returncode": error.returncode,
                                                   "timed_out": error.timed_out, "cancelled": error.cancelled}
                    if isinstance(error, (KeyboardInterrupt, SystemExit)):
                        interrupted = error
                finally:
                    self._cleanup_worktrees(row["id"], result)
                finished = self._finish(row, result)
                if interrupted is not None:
                    raise interrupted
                return finished
            finally:
                self._lock_fd = None


def smoke():
    """CPU-only durability/FIFO/stop/timeout proof; never runs training or a GPU."""
    with tempfile.TemporaryDirectory(prefix="rl-robot-queue-smoke-") as temporary:
        root = Path(temporary)
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()
        git("init", "-b", "autoresearch/smoke")
        git("-c", "user.name=Queue smoke", "-c", "user.email=queue-smoke@invalid", "commit", "--allow-empty", "-m", "isolated smoke")
        revision = git("rev-parse", "HEAD")
        queue = Queue(root, root / "state", {})
        first = queue.submit("autoresearch/smoke", revision, "isolated first")
        second = queue.submit(revision, revision, "isolated second")
        reopened = Queue(root, root / "state", {})
        with gpu_lock(root / "smoke.lock") as fd:
            reopened._lock_fd = fd
            row = reopened._claim()
            if row["id"] != first:
                raise QueueError("FIFO claim failed")
            try:
                reopened._run_process([sys.executable, "-I", "-c", "import time; time.sleep(30)"], root,
                                      root / "timeout.log", 0.1, first)
            except ChildFailure as error:
                if not error.timed_out:
                    raise
            else:
                raise QueueError("Timeout did not terminate the process")
            reopened._recover()
            reopened._lock_fd = None
        stopped = reopened.stop("isolated smoke completed")
        try:
            reopened.submit(revision, revision, "must refuse")
        except QueueStopped:
            pass
        else:
            raise QueueError("Stopped queue accepted submission")
        rows = reopened.status()
        if [item["status"] for item in rows] != ["failed", "cancelled"] or stopped["cancelled"] != [second]:
            raise QueueError("Durable recovery/cancellation failed")
        comparison = paired_comparison([2.] * 5, [1.] * 5)
        if comparison["verdict"] != "improvement":
            raise QueueError("Paired comparison failed")
        return {"status": "ok", "gpu_used": False, "checks": ["FIFO", "durable reopen", "timeout kill/wait",
                "abandoned recovery", "stop cancellation", "stopped submission refusal", "paired comparison"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=TRUSTED_ROOT)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    submit = commands.add_parser("submit")
    submit.add_argument("--candidate", required=True)
    submit.add_argument("--baseline", required=True)
    submit.add_argument("--hypothesis", required=True)
    worker = commands.add_parser("work")
    worker.add_argument("--once", action="store_true", help="Run at most one queued job; never start a daemon")
    commands.add_parser("status")
    stop = commands.add_parser("stop")
    stop.add_argument("--reason", required=True)
    commands.add_parser("smoke", help="Run an isolated CPU-only queue lifecycle and timeout smoke")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "smoke":
            output = smoke()
        else:
            queue = Queue(arguments.root, arguments.state, arguments.config)
            if arguments.command == "init":
                output = {"database": str(queue.database), "state": str(queue.state), "stopped": bool(queue._stopped())}
            elif arguments.command == "submit":
                output = {"id": queue.submit(arguments.candidate, arguments.baseline, arguments.hypothesis)}
            elif arguments.command == "status":
                output = queue.status()
            elif arguments.command == "stop":
                output = queue.stop(arguments.reason)
            else:
                output = []
                while True:
                    result = queue.run_one()
                    if result is None:
                        break
                    output.append(result)
                    if arguments.once:
                        break
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    except (QueueError, ValueError, OSError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
