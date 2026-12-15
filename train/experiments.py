"""Prepare and explicitly run isolated, sequential overnight learning trials."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE = ROOT / "training-runs" / "overnight-lr-comparison"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def source_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "snapshot (see deployment.json)"


def save(state, plan):
    state = Path(state)
    temporary = state / "manifest.json.tmp"
    temporary.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    temporary.replace(state / "manifest.json")


def prepare(state, transitions=30_000_000, seed=42, *, smoke=False, metrics_dir=None):
    state = Path(state).resolve()
    if transitions <= 0:
        raise ValueError("transitions must be positive")
    if state.exists() and any(state.iterdir()):
        raise ValueError("state directory must be empty; existing plans/artifacts cannot be overwritten")
    state.mkdir(parents=True, exist_ok=True)
    config = {"seed": seed, "grid": 2 if smoke else 8, "batch_size": 1 if smoke else 8,
              "episode_length": 3 if smoke else 256, "device": "CPU" if smoke else "METAL",
              "simulator_precision": "fp32", "mixed_precision_training": False,
              "jit": 2, "jitbeam": 2, "log_every": 10, "save_every": 500}
    steps = config["batch_size"] * config["episode_length"]
    batches = (transitions + steps - 1) // steps
    plan = {"schema_version": 1, "status": "prepared", "created": timestamp(), "smoke": smoke,
            "source_revision": source_revision(), "config": config,
            "target_transitions_per_run": transitions, "batches_per_run": batches,
            "actual_transitions_per_run": batches * steps,
            "metrics_directory": str(Path(metrics_dir).resolve() if metrics_dir else state / "metrics"),
            "runs": [{"name": f"lr-{rate}", "learning_rate": rate, "status": "pending"}
                     for rate in (1e-4, 1e-5)]}
    save(state, plan)
    return plan


def classify_result(result, batches, transitions):
    actual_batches = result["actual_batches"]
    actual_transitions = result["actual_transitions"]
    if (result.get("schema_version") != 1 or not isinstance(actual_batches, int)
            or not isinstance(actual_transitions, int) or actual_batches < 0
            or actual_transitions != actual_batches * (transitions // batches)):
        raise ValueError("invalid or inconsistent training completion counts")
    complete = actual_batches == batches and actual_transitions == transitions
    verdict = {"status": "completed" if complete else "failed", "budget_completed": complete,
               "actual_batches": actual_batches, "actual_transitions": actual_transitions,
               "numerical_health": result.get("numerical_health", "unobserved")}
    if result.get("outcome") == "interrupted":
        verdict["status"] = "interrupted"
    elif result.get("outcome") != "completed" or result.get("error"):
        verdict["status"] = "failed"
    if verdict["status"] == "completed":
        verdict["completion"] = ("completed-but-nonfinite" if verdict["numerical_health"] == "nonfinite"
                                 else "completed" if verdict["numerical_health"] == "finite"
                                 else "completed-health-unobserved")
    else:
        verdict["error"] = (result.get("error") or
                            f"{actual_batches}/{batches} batches, {actual_transitions}/{transitions} transitions")
    return verdict


def run(state, *, pending_only=False):
    state = Path(state).resolve()
    with (state / "runner.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another runner owns this plan") from exc
        plan = json.loads((state / "manifest.json").read_text())
        if not pending_only and (plan["status"] != "prepared"
                                 or any(trial["status"] != "pending" for trial in plan["runs"])):
            raise ValueError("plan has already started; --pending-only only starts never-started trials")
        trials = [trial for trial in plan["runs"] if trial["status"] == "pending"]
        if not trials:
            raise ValueError("no pending trials")
        for trial in trials:
            if (state / trial["name"]).exists():
                raise ValueError(f"existing artifacts for pending trial {trial['name']}; refusing overwrite")
        historical = [{"name": trial["name"], "status": trial["status"], "error": trial.get("error")}
                      for trial in plan["runs"] if trial["status"] in ("failed", "interrupted")]
        stopped = False
        child = None

        def interrupt(signum, frame):
            nonlocal stopped
            stopped = True
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGINT)

        previous = signal.signal(signal.SIGINT, interrupt)
        plan.update(status="running", started=timestamp())
        save(state, plan)
        failed = False
        try:
            for trial in trials:
                if stopped:
                    break
                directory = state / trial["name"]
                directory.mkdir()
                result_file = directory / "training-result.json"
                trial.update(status="running", started=timestamp(), source_revision=source_revision())
                save(state, plan)
                config = plan["config"]
                command = [sys.executable, "-m", "train.main", "--device", config["device"],
                           "--maze", str(config["grid"]), str(config["grid"]),
                           "--batch-size", str(config["batch_size"]),
                           "--episode-length", str(config["episode_length"]),
                           "--batches", str(plan["batches_per_run"]), "--seed", str(config["seed"]),
                           "--learning-rate", str(trial["learning_rate"]), "--simulator-precision", "fp32",
                           "--save-every", "500", "--log-every", "10", "--run-name", trial["name"],
                           "--checkpoint-dir", str(directory / "checkpoints"),
                           "--result-file", str(result_file), "--metrics-dir", plan["metrics_directory"]]
                print(f"Starting {trial['name']}: {plan['actual_transitions_per_run']:,} transitions", flush=True)
                try:
                    with (directory / "train.log").open("x") as log:
                        child = subprocess.Popen(command, cwd=ROOT,
                                                 env={**os.environ, "JIT": "2", "JITBEAM": "2", "PYTHONUNBUFFERED": "1"},
                                                 stdout=log, stderr=subprocess.STDOUT)
                        trial["pid"] = child.pid
                        save(state, plan)
                        returncode = child.wait()
                        child = None
                    trial["returncode"] = returncode
                    if stopped or returncode in (130, -signal.SIGINT):
                        trial.update(status="interrupted", error="operator or child interrupted")
                    else:
                        result = json.loads(result_file.read_text())
                        trial.update(classify_result(result, plan["batches_per_run"],
                                                     plan["actual_transitions_per_run"]))
                        if returncode and trial["status"] != "interrupted":
                            trial.update(status="failed", error=trial.get("error") or f"child exited {returncode}")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    child = None
                    trial.update(status="interrupted" if stopped else "failed", error=str(exc))
                trial["finished"] = timestamp()
                stopped |= trial["status"] == "interrupted"
                failed |= trial["status"] == "failed"
                save(state, plan)
            if historical:
                plan["historical_failures"] = historical
            plan["status"] = ("interrupted" if stopped else "failed" if failed else
                              "completed_with_failures" if historical else "completed")
            plan["finished"] = timestamp()
            save(state, plan)
            return 130 if stopped else 1 if failed else 0
        finally:
            signal.signal(signal.SIGINT, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--transitions", type=int, default=30_000_000)
    preparation.add_argument("--seed", type=int, default=42)
    preparation.add_argument("--metrics-dir", type=Path)
    preparation.add_argument("--smoke", action="store_true", help="Explicit tiny CPU verification workload")
    execution = commands.add_parser("run")
    execution.add_argument("--pending-only", action="store_true")
    commands.add_parser("status")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            plan = prepare(args.state, args.transitions, args.seed, smoke=args.smoke, metrics_dir=args.metrics_dir)
            print(json.dumps(plan, indent=2))
        elif args.command == "run":
            raise SystemExit(run(args.state, pending_only=args.pending_only))
        else:
            print((args.state / "manifest.json").read_text())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
