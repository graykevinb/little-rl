"""Explicit-start omp research controller. No model/GPU work at import or prepare."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from autoresearch.queue import Queue
from autoresearch.progress import Progress

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "autoresearch/config.json"


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def parse_reply(text: str, required: tuple[str, ...]) -> dict:
    """Print-mode notices may precede the final object; take the last valid reply."""
    decoder = json.JSONDecoder()
    found = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict) and all(key in value for key in required):
            found = value
    if found is None:
        raise ValueError(f"Model did not return required JSON fields: {required}")
    return found


def review_passes(review: dict) -> bool:
    return all(review.get(field) is True for field in
               ("invariants_preserved", "tests_sane", "regression_coverage_sufficient"))


def plateau_eligible(state: dict, results: list[dict], config: dict) -> bool:
    window = config["plateau_window"]
    current = [item for item in results if item.get("baseline_revision") == state["accepted_revision"]
               and not item.get("verification_only")]
    tail = current[-window:]
    return (state.get("full_capture_verified") is True
            and state.get("gpu_utilization_verified") is True
            and len(tail) == window
            and all(item.get("verdict") in ("negative", "negligible")
                    and item.get("semantic_review_passed") is True for item in tail)
            and set(config["required_bottlenecks"]).issubset(state.get("coverage", [])))


def result_digest(result: dict) -> dict:
    """Keep raw measurements in artifacts, not in every expensive model prompt."""
    keys = ("id", "job_id", "verdict", "status", "baseline_revision", "candidate_revision",
            "speedup", "stats", "statistics", "error", "regression", "report_path",
            "result_path", "promotion_eligible")
    digest = {key: result[key] for key in keys if key in result}
    capture = result.get("capture_evidence", {})
    digest["capture_evidence"] = {key: value for key, value in capture.items()
                                  if key not in ("warmup_batches", "measured_batches", "diagnostic_batches")}
    gpu = result.get("gpu_utilization", {})
    digest["gpu_utilization"] = {key: value for key, value in gpu.items()
                                 if key not in ("samples", "runs", "paired_differences")}
    return digest


def experiment_digest(record: dict) -> dict:
    return {"hypothesis": record["assignment"]["hypothesis"], "bottleneck": record["assignment"]["bottleneck"],
            "verdict": record["verdict"], "baseline_revision": record["baseline_revision"],
            "candidate_revision": record["candidate_revision"], "report_path": record["report_path"],
            "observer": record.get("observer"), "result": result_digest(record.get("result", {}))}


def promotable(record: dict, capture_already_verified: bool, effect: float) -> bool:
    if record.get("verification_only"):
        return False
    if not record.get("semantic_review_passed"):
        return False
    full_capture = (record["review"].get("full_capture_verified") is True
                    and record["result"].get("capture_evidence", {}).get("full_batch_capture_verified") is True)
    if capture_already_verified and not full_capture:
        return False
    if record.get("verdict") == "improvement":
        return True
    # Secondary wins are not labelled throughput speedups, and must rule out a
    # meaningful throughput slowdown rather than merely fail a significance test.
    nonregressing = (record.get("verdict") == "negligible"
                     and record["result"].get("stats", {}).get("lower", 0) >= 1 / (1 + effect))
    capture_progress = not capture_already_verified and record["review"].get("capture_progress") is True
    utilization_progress = (capture_already_verified
                            and record["review"].get("gpu_utilization_progress") is True
                            and record["result"].get("gpu_utilization", {}).get("lower_difference", 0) > 0)
    return nonregressing and (capture_progress or utilization_progress)


class Controller:
    def __init__(self, state: Path, config: Path = DEFAULT_CONFIG):
        self.directory = state.resolve()
        self.config_path = config.resolve()
        self.config = json.loads(self.config_path.read_text())
        if self.config.get("researchers") != 2:
            raise ValueError("This workflow requires exactly two researchers")
        self.path = self.directory / "controller.json"
        self.queue = Queue(ROOT, self.directory, self.config_path)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else None
        self.progress = Progress(self.directory)
        self.queue.progress = self.progress

    def persist(self):
        save_json(self.path, self.state)
        self.report()

    @contextmanager
    def exclusive(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "controller.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another controller owns this run") from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def prepare(self, baseline: str = "HEAD"):
        if self.state:
            raise ValueError("Run already prepared; use run/status with the same state directory")
        revision = git(ROOT, "rev-parse", "--verify", baseline + "^{commit}")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        branch = "autoresearch/accepted-" + run_id
        accepted = self.directory / "workspaces/accepted"
        accepted.parent.mkdir(parents=True, exist_ok=True)
        git(ROOT, "worktree", "add", "-b", branch, str(accepted), revision)
        self.state = {"run_id": run_id, "status": "prepared", "round": 0,
                      "integration_branch": branch, "accepted_workspace": str(accepted),
                      "original_revision": revision, "accepted_revision": revision,
                      "full_capture_verified": False, "gpu_utilization_verified": False,
                      "coverage": [], "experiments": [], "config": self.config,
                      "pending": [], "stop_reason": None}
        save_json(self.directory / "contract.json", self.config)
        self.persist()
        return self.state

    def check_contract(self):
        previous = {key: value for key, value in self.state["config"].items() if key != "gpu_sampler"}
        current = {key: value for key, value in self.config.items() if key != "gpu_sampler"}
        if previous != current:
            raise ValueError("Contract changed during run; create a new run for a new workload")
        self.state["config"] = self.config
        if not self.state["integration_branch"].startswith("autoresearch/"):
            raise ValueError("Integration must remain on an autoresearch branch")
        actual = git(Path(self.state["accepted_workspace"]), "branch", "--show-current")
        if actual != self.state["integration_branch"]:
            raise ValueError("Integration workspace branch changed externally")
        if git(Path(self.state["accepted_workspace"]), "rev-parse", "HEAD") != self.state["accepted_revision"]:
            raise ValueError("Integration revision changed externally; refusing an implicit baseline change")

    def stopped(self) -> bool:
        return (self.directory / "STOP").exists()

    def model(self, role: str, slot: str, cwd: Path, payload: dict, required: tuple[str, ...]) -> dict:
        if self.stopped():
            raise InterruptedError("Stop requested")
        session_dir = self.directory / "sessions" / slot
        session_dir.mkdir(parents=True, exist_ok=True)
        sessions = list(session_dir.glob("*.jsonl"))
        command = ["omp", "-p", "--model", self.config["models"][role],
                   "--thinking", "low" if role == "observer" else "high",
                   "--cwd", str(cwd), "--session-dir", str(session_dir),
                   "--prompt-cache-key", self.state["run_id"] + "-" + slot,
                   "--no-title", "--no-extensions", "--no-lsp", "--no-skills",
                   "--config", str(ROOT / ".omp/autoresearch.yml"),
                   "--extension", str(ROOT / "autoresearch/guard.ts"),
                   "--append-system-prompt", str(ROOT / f"autoresearch/prompts/{role}.md"),
                   "--tools", "read,find,grep,glob,edit,write" if role == "researcher" else "read,find,grep,glob",
                   "--approval-mode", "yolo", "--max-time", str(self.config["model_timeout_seconds"])]
        if sessions:
            # Explicit role-local path avoids terminal breadcrumbs selecting the
            # observer's session when both roles share the integration workspace.
            latest = max(sessions, key=lambda path: path.stat().st_mtime_ns)
            command.extend(["--session", str(latest)])
        log_dir = self.directory / "model-calls"
        log_dir.mkdir(exist_ok=True)
        call_id = slot + "-" + uuid.uuid4().hex[:10]
        request = json.dumps(payload, indent=2)
        (log_dir / (call_id + ".request.json")).write_text(request)
        output_path = log_dir / (call_id + ".log")
        env = dict(os.environ, OMP_RESEARCH_ROLE=role, PI_EDIT_VARIANT="hashline", PI_STRICT_EDIT_MODE="1")
        label = f"{slot}: {payload.get('operation', 'implement hypothesis' if role == 'researcher' else 'interpret result')}"
        with self.progress.operation(label, log=output_path) as progress, output_path.open("w+") as output:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output,
                                       stderr=subprocess.STDOUT, env=env, text=True, start_new_session=True)
            try:
                progress.update(pid=process.pid)
                process.stdin.write(request)
                process.stdin.close()
                deadline = time.monotonic() + self.config["model_timeout_seconds"] + 30
                while process.poll() is None:
                    if self.stopped() or time.monotonic() > deadline:
                        raise InterruptedError("Stop requested or model time limit reached")
                    time.sleep(0.25)
                output.seek(0)
                text = output.read()
                if process.returncode:
                    raise RuntimeError(f"{slot} failed with exit {process.returncode}; see {output_path}")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            return parse_reply(text, required)

    def planning(self):
        return self.model("coordinator", "coordinator", Path(self.state["accepted_workspace"]),
                          {"operation": "audit tests and plan next round",
                           "state": {key: value for key, value in self.state.items() if key not in ("experiments", "pending")},
                           "recent_results": [experiment_digest(r) for r in self.state["experiments"][-self.config["plateau_window"]:]],
                           "contract": self.config,
                           "plateau_eligible": plateau_eligible(self.state, self.state["experiments"], self.config),
                           "instruction": "Use planning schema. Inspect source and tests. Exactly two independent assignments. No successful stop before deterministic plateau eligibility."},
                          ("tests_sane", "issues", "assignments", "plateau_confirmed", "coverage"))

    def candidate(self, index: int, assignment: dict):
        slot = f"researcher-{index}"
        branch = f"autoresearch/{self.state['run_id']}-r{self.state['round']}-{slot}"
        workspace = self.directory / "workspaces" / slot
        artifact = self.directory / "candidates" / f"r{self.state['round']}-{slot}.json"
        cached = json.loads(artifact.read_text()) if artifact.exists() else {}
        if cached.get("candidate_revision"):
            return cached
        if not workspace.exists():
            git(ROOT, "worktree", "add", "-b", branch, str(workspace), self.state["accepted_revision"])
        elif git(workspace, "branch", "--show-current") != branch:
            # Prior candidate changes were committed on their own branch. Never
            # reset/clean a workspace or erase uncommitted user work.
            git(workspace, "switch", "-c", branch, self.state["accepted_revision"])
        reply = cached.get("researcher")
        if reply is None:
            reply = self.model("researcher", slot, workspace,
                               {"assignment": assignment, "baseline": self.state["accepted_revision"],
                                "previous_results": [experiment_digest(r) for r in self.state["experiments"][-4:]],
                                "instruction": "Implement one hypothesis; use researcher JSON schema. No execution. If a previous turn was interrupted, inspect existing changes and finish this same hypothesis."},
                               ("hypothesis", "mechanism", "changed", "risks", "required_regressions", "negative_finding"))
            save_json(artifact, {"researcher": reply})
        changed = git(workspace, "diff", "--name-only", "HEAD").splitlines()
        untracked = git(workspace, "ls-files", "--others", "--exclude-standard").splitlines()
        paths = changed + untracked
        baseline_tests = set(git(workspace, "ls-tree", "-r", "--name-only", "HEAD", "--", "tests").splitlines())
        if any(not path.endswith(".py") or not (
                path.startswith(("sim/", "train/")) or (
                    path.startswith("tests/test_") and path not in baseline_tests)) for path in paths):
            raise ValueError(f"Researcher changed forbidden files or existing tests: {paths}")
        record = {"branch": branch, "workspace": str(workspace), "assignment": assignment,
                  "researcher": reply, "baseline_revision": self.state["accepted_revision"]}
        if not paths:
            head = git(workspace, "rev-parse", "HEAD")
            if head == self.state["accepted_revision"]:
                record.update(verdict="negative-hypothesis", candidate_revision=head)
            else:
                # Recover an interruption after committing but before saving.
                record["candidate_revision"] = head
            save_json(artifact, record)
            return record
        git(workspace, "add", "--", *paths)
        git(workspace, "-c", "user.name=omp autoresearch", "-c", "user.email=autoresearch@localhost",
            "commit", "-m", f"autoresearch: {assignment['hypothesis'][:100]}")
        record["candidate_revision"] = git(workspace, "rev-parse", "HEAD")
        save_json(artifact, record)
        return record

    def review(self, candidate: dict, result=None):
        return self.model("coordinator", "coordinator", Path(self.state["accepted_workspace"]),
                          {"operation": "candidate review after timing" if result else "candidate preflight review",
                           "candidate": candidate, "result": result_digest(result) if result else None,
                           "instruction": "Use candidate review schema. Read candidate source at workspace path and existing tests. Validate exact model equivalence, sufficient sane regression coverage, and real capture evidence."},
                          ("invariants_preserved", "tests_sane", "regression_coverage_sufficient",
                           "capture_progress", "gpu_utilization_progress", "full_capture_verified", "reasons"))

    def record_local(self, candidate: dict, verdict: str, reasons: list[str]):
        directory = self.directory / "findings" / ("r" + str(self.state["round"]) + "-" + uuid.uuid4().hex[:8])
        record = dict(candidate, verdict=verdict, reasons=reasons, report_path=str(directory / "report.md"))
        save_json(directory / "result.json", record)
        (directory / "report.md").write_text("# " + candidate["assignment"]["hypothesis"] + "\n\n"
                                             + "Verdict: **" + verdict + "**\n\n"
                                             + "\n".join("- " + reason for reason in reasons) + "\n")
        self.state["experiments"].append(record)
        self.persist()

    def process_candidate(self, candidate: dict):
        key = candidate.get("record_key", candidate["branch"])
        if any(record.get("record_key", record.get("branch")) == key for record in self.state["experiments"]):
            return
        if candidate.get("verdict") == "negative-hypothesis":
            self.record_local(candidate, "negative-hypothesis", [candidate["researcher"].get("negative_finding") or "No implementation change justified."])
            return
        preflight = candidate.get("preflight")
        if preflight is None:
            preflight = candidate["preflight"] = self.review(candidate)
            self.persist()
        if not review_passes(preflight):
            self.record_local(candidate, "rejected-preflight", preflight["reasons"])
            return
        job_id = candidate.get("job_id")
        if job_id is None:
            matches = [job for job in self.queue.status()
                       if job["candidate_revision"] == candidate["candidate_revision"]
                       and job["baseline_revision"] == candidate["baseline_revision"]
                       and job["hypothesis"] == candidate["assignment"]["hypothesis"]]
            job_id = matches[-1]["id"] if matches else self.queue.submit(
                "refs/heads/" + candidate["branch"], candidate["baseline_revision"],
                candidate["assignment"]["hypothesis"])
            candidate["job_id"] = job_id
            self.persist()
        result = self.queue.result(job_id)
        while result is None:
            with self.progress.operation(f"serialized experiment {job_id}"):
                executed = self.queue.run_one()
            if executed is None:
                raise RuntimeError("Submitted experiment is not runnable; inspect queue status")
            result = self.queue.result(job_id)
        postflight = candidate.get("postflight")
        if postflight is None:
            postflight = candidate["postflight"] = self.review(candidate, result)
            self.persist()
        observer = self.model("observer", "observer", Path(self.state["accepted_workspace"]),
                              {"experiment": result_digest(result), "review": postflight,
                               "instruction": "Use observer schema. Summarize measured facts and negative lessons."},
                              ("highlights", "negative_findings", "warnings", "next_questions"))
        supplement = self.directory / "observations" / str(job_id)
        save_json(supplement / "observer.json", observer)
        save_json(supplement / "review.json", postflight)
        verdict = result.get("verdict", result.get("status"))
        record = dict(candidate, result=result, verdict=verdict, semantic_review_passed=review_passes(postflight),
                      review=postflight, observer=observer, report_path=str(supplement / "report.md"))
        (supplement / "report.md").write_text("# Experiment " + str(job_id) + " interpretation\n\n"
            + "Verdict: **" + str(verdict) + "**\n\n"
            + "\n".join("- " + text for text in observer["highlights"])
            + "\n\n## Negative findings\n\n" + "\n".join("- " + text for text in observer["negative_findings"])
            + "\n\n## Sol review\n\n" + "\n".join("- " + text for text in postflight["reasons"])
            + f"\n\n[Raw measurements and regression logs](../../experiments/{job_id:06d}/report.md)\n")
        self.state["experiments"].append(record)
        if review_passes(postflight):
            category = candidate["assignment"]["bottleneck"]
            if category not in self.state["coverage"]:
                self.state["coverage"].append(category)
        if candidate.get("verification_only"):
            verified = (review_passes(postflight) and postflight.get("full_capture_verified") is True
                        and result.get("capture_evidence", {}).get("full_batch_capture_verified") is True)
            self.state["gpu_utilization_verified"] = verified and result.get("gpu_utilization", {}).get("status") == "measured"
            if not self.state["gpu_utilization_verified"]:
                self.state.update(status="blocked", stop_reason="Capture/telemetry refresh did not satisfy runtime and Sol review gates. See the experiment report; this is not successful completion.")
        self.persist()

    def promote(self):
        current = self.state["accepted_revision"]
        records = [r for r in self.state["experiments"] if r.get("baseline_revision") == current
                   and promotable(r, self.state["full_capture_verified"], self.config["minimum_effect"])]
        if not records:
            return
        # Only choose a measured complete candidate, never merge two unmeasured patches.
        def rank(record):
            full = (record["review"].get("full_capture_verified") is True
                    and record["result"].get("capture_evidence", {}).get("full_batch_capture_verified") is True)
            return (full, record["review"].get("capture_progress") is True if not self.state["full_capture_verified"] else False,
                    record["result"].get("speedup", 1),
                    record["result"].get("gpu_utilization", {}).get("lower_difference", 0))
        winner = max(records, key=rank)
        workspace = Path(self.state["accepted_workspace"])
        git(workspace, "merge", "--ff-only", winner["candidate_revision"])
        self.state["accepted_revision"] = winner["candidate_revision"]
        self.state["coverage"] = []
        evidence = winner["result"].get("capture_evidence", {})
        self.state["full_capture_verified"] = (winner["review"].get("full_capture_verified") is True
                                               and evidence.get("full_batch_capture_verified") is True)
        telemetry = winner["result"].get("gpu_utilization", {})
        self.state["gpu_utilization_verified"] = telemetry.get("status") == "measured"
        if self.state["full_capture_verified"] and not self.state["gpu_utilization_verified"]:
            self.state.update(status="blocked", stop_reason="Full capture reached, but real GPU telemetry is unavailable. Authorize only the sampler or configure an approved collector, then resume. This is not successful completion.")
        self.persist()

    def run(self, rounds: int | None = None):
        if not self.state:
            raise ValueError("Run prepare first")
        if self.state["status"] in ("completed", "stopped") or self.stopped():
            raise ValueError("Run is terminal; prepare a new state directory")
        self.check_contract()
        self.progress.recover()
        self.progress.event(f"RUN {self.state['run_id']} | round {self.state['round']} | accepted {self.state['accepted_revision'][:12]}")
        self.progress.event(f"Status: uv run python -m autoresearch.controller --state {self.directory} status")
        self.state["status"] = "running"
        self.state["stop_reason"] = None
        self.persist()
        completed_rounds = 0
        try:
            while self.state["status"] == "running" and (rounds is None or completed_rounds < rounds):
                if self.stopped():
                    raise InterruptedError("Stop requested")
                if (not self.state["pending"] and self.state["full_capture_verified"]
                        and not self.state["gpu_utilization_verified"]):
                    attempt = uuid.uuid4().hex[:10]
                    self.state["pending"] = [{
                        "record_key": "telemetry-" + attempt, "verification_only": True,
                        "branch": self.state["integration_branch"],
                        "workspace": self.state["accepted_workspace"],
                        "candidate_revision": self.state["accepted_revision"],
                        "baseline_revision": self.state["accepted_revision"],
                        "assignment": {"hypothesis": "Refresh accepted-revision GPU telemetry " + attempt,
                                       "bottleneck": "host-dispatch-gaps"},
                        "researcher": {"mechanism": "Unchanged accepted code; verification only, not a speedup."}}]
                    self.persist()
                if self.state["pending"]:
                    while self.state["pending"]:
                        self.process_candidate(self.state["pending"][0])
                        self.state["pending"].pop(0)
                        self.persist()
                    self.promote()
                    completed_rounds += 1
                    continue
                assignments = self.state.get("active_assignments")
                if assignments is None:
                    plan = self.planning()
                    save_json(self.directory / "plans" / f"round-{self.state['round'] + 1}.json", plan)
                    if plan["tests_sane"] is not True:
                        self.state.update(status="blocked", stop_reason="Test sanity audit failed: " + "; ".join(plan["issues"]))
                        break
                    if plan["plateau_confirmed"] is True and plateau_eligible(self.state, self.state["experiments"], self.config):
                        self.state.update(status="completed", stop_reason="Verified full JIT capture, measured GPU utilization and adequately measured plateau.")
                        self.queue.stop(self.state["stop_reason"])
                        break
                    assignments = plan["assignments"]
                    if len(assignments) != 2 or any(a.get("bottleneck") not in self.config["required_bottlenecks"] for a in assignments):
                        raise ValueError("Coordinator must assign exactly two valid independent bottlenecks")
                    self.state["round"] += 1
                    self.state["active_assignments"] = assignments
                    self.persist()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(self.candidate, i + 1, assignment) for i, assignment in enumerate(assignments)]
                    candidates = [future.result() for future in futures]
                self.state["pending"] = candidates
                self.state.pop("active_assignments", None)
                self.persist()
                while self.state["pending"]:
                    self.process_candidate(self.state["pending"][0])
                    self.state["pending"].pop(0)
                    self.persist()
                self.promote()
                completed_rounds += 1
            if self.state["status"] == "running":
                self.state["status"] = "paused"
        except (Exception, KeyboardInterrupt) as error:
            self.state.update(status="stopped" if self.stopped() else "blocked", stop_reason=str(error) or "Interrupted")
            raise
        finally:
            self.persist()
            self.progress.event(f"RUN {self.state['status'].upper()} | {self.state.get('stop_reason') or 'round limit reached'}")

    def report(self):
        state = self.state
        lines = ["# Autoresearch report", "", f"Status: **{state['status']}**", "",
                 f"Integration branch: `{state['integration_branch']}`",
                 f"Accepted revision: `{state['accepted_revision']}`", "",
                 f"Full batch JIT capture verified: **{state['full_capture_verified']}**",
                 f"Real GPU utilization measured: **{state['gpu_utilization_verified']}**",
                 "", "All timing claims require JIT=2 JITBEAM=2 and the fixed contract.", "",
                 "## Experiments (including negative and inconclusive results)", ""]
        for record in state["experiments"]:
            report = Path(record["report_path"]).relative_to(self.directory)
            lines.append(f"- **{record['verdict']}** — [{record['assignment']['hypothesis']}]({report})")
            for highlight in record.get("observer", {}).get("highlights", [])[:3]:
                lines.append("  - " + highlight)
            for finding in record.get("observer", {}).get("negative_findings", []):
                lines.append("  - " + finding)
        if state.get("stop_reason"):
            lines += ["", "## Stop / blocker", "", state["stop_reason"]]
        (self.directory / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / "autoresearch/results")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Create branch/workspace only; no model or GPU calls")
    prepare.add_argument("--baseline", default="HEAD")
    run = commands.add_parser("run", help="Explicitly start model research and serialized benchmarking")
    run.add_argument("--rounds", type=int, help="Pause after N rounds; not a successful completion")
    status = commands.add_parser("status", help="Show owner liveness, phases, logs and resume guidance")
    status.add_argument("--json", action="store_true", help="Machine-readable controller, queue and progress state")
    stop = commands.add_parser("stop")
    stop.add_argument("reason")
    args = parser.parse_args()
    if args.action == "run" and args.rounds is not None and args.rounds <= 0:
        parser.error("--rounds must be positive")
    controller = Controller(args.state, args.config)
    if args.action == "stop":
        controller.directory.mkdir(parents=True, exist_ok=True)
        (controller.directory / "STOP").write_text(args.reason + "\n")
        controller.queue.stop(args.reason)
        if controller.state:
            try:
                with controller.exclusive():
                    controller.state.update(status="stopped", stop_reason=args.reason)
                    controller.persist()
            except RuntimeError:
                pass  # The running owner observes STOP and writes terminal state.
        print("Stop requested; no new work will be admitted.")
    elif args.action == "status":
        with (controller.directory / "controller.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                owner_active = True
            else:
                owner_active = False
                fcntl.flock(lock, fcntl.LOCK_UN)
        jobs = controller.queue.status()
        progress = controller.progress.snapshot(owner_active)
        if args.json:
            print(json.dumps({"controller": controller.state, "queue": jobs,
                              "owner_active": owner_active, "progress": progress}, indent=2))
        else:
            state = controller.state
            if not state:
                print("Not prepared.")
                return
            effective = "interrupted" if state["status"] == "running" and not owner_active else state["status"]
            print(f"State: {effective} | controller {'active' if owner_active else 'not running'} | round {state['round']}")
            print(f"Accepted: {state['accepted_revision']}")
            print(f"Experiments: {len(state['experiments'])} | pending candidates: {len(state['pending'])} | queue jobs: {len(jobs)}")
            print(f"Gates: full capture={state['full_capture_verified']}, GPU telemetry={state['gpu_utilization_verified']}")
            if state.get("stop_reason"):
                print(f"Reason: {state['stop_reason']}")
            for item in progress:
                if item["status"] == "running":
                    print(f"Active: {item['label']} | {item['elapsed_seconds']}s at {item['updated_at']} | PID {item.get('pid', '-')}")
                    if item.get("log"):
                        print(f"  Log: {item['log']} ({item.get('log_bytes', 0)} bytes)")
            for item in progress[-3:]:
                if item["status"] != "running":
                    print(f"Last: {item['status']} — {item['label']} | {item['elapsed_seconds']}s")
                    if item.get("log"):
                        print(f"  Log: {item['log']}")
            if not progress:
                logs = sorted((controller.directory / "model-calls").glob("*.log"), key=lambda path: path.stat().st_mtime)
                if logs:
                    print(f"Last model log: {logs[-1]} ({logs[-1].stat().st_size} bytes)")
            print(f"Report: {controller.directory / 'report.md'}")
            if not owner_active and effective not in ("stopped", "completed") and not controller.stopped():
                print(f"Resume (not started by status): uv run python -m autoresearch.controller --state {controller.directory} run")
    else:
        with controller.exclusive():
            if args.action == "prepare":
                controller.prepare(args.baseline)
                print(f"Prepared {controller.state['integration_branch']}; not started.")
            else:
                controller.run(args.rounds)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Inspect controller status before resuming.", file=sys.stderr, flush=True)
        raise SystemExit(130) from None
