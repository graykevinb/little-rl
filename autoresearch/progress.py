"""Local process visibility only: never makes model calls or changes benchmark timing."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Progress:
    def __init__(self, directory, interval=15):
        self.directory = Path(directory) / "progress"
        self.interval = interval
        self.lock = threading.Lock()

    def event(self, message):
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            entry = {"time": stamp(), "message": message}
            with (self.directory / "events.jsonl").open("a") as output:
                output.write(json.dumps(entry) + "\n")
            print(f"[{entry['time']}] {message}", file=sys.stderr, flush=True)

    @contextmanager
    def operation(self, label, log=None):
        operation = Operation(self, label, log)
        operation.save()
        self.event(f"START {label}" + (f" | log: {log}" if log else ""))
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(self.interval):
                operation.save()
                self.event(f"WAIT {label} | {time.monotonic() - operation.started:.0f}s elapsed"
                           + (f" | PID {operation.data['pid']}" if operation.data.get("pid") else "")
                           + (f" | log {operation.data['log_bytes']} bytes" if log else ""))

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield operation
        except BaseException as error:
            operation.data.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                                  error=str(error) or type(error).__name__)
            raise
        else:
            operation.data["status"] = "completed"
        finally:
            stop.set()
            thread.join()
            operation.save()
            self.event(f"{operation.data['status'].upper()} {label} | {time.monotonic() - operation.started:.1f}s elapsed"
                       + (f" | {operation.data['error']}" if operation.data.get("error") else ""))

    def snapshot(self, owner_active):
        operations = []
        if self.directory.exists():
            for path in self.directory.glob("*.json"):
                item = json.loads(path.read_text())
                if item["status"] == "running" and not owner_active:
                    item["status"] = "interrupted (controller no longer owns run)"
                operations.append(item)
        return sorted(operations, key=lambda item: item["started_at"])

    def recover(self):
        """Called only by the exclusive run owner, before starting new work."""
        with self.lock:
            for path in self.directory.glob("*.json"):
                item = json.loads(path.read_text())
                if item["status"] == "running":
                    item.update(status="interrupted", error="Previous controller lost ownership", updated_at=stamp())
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(item, indent=2) + "\n")
                    temporary.replace(path)



class Operation:
    def __init__(self, progress, label, log):
        self.progress = progress
        self.started = time.monotonic()
        self.path = progress.directory / (uuid.uuid4().hex + ".json")
        self.data = {"label": label, "status": "running", "started_at": stamp(),
                     "controller_pid": os.getpid(), "log": str(log) if log else None}

    def update(self, **fields):
        with self.progress.lock:
            self.data.update(fields)
        self.save()

    def save(self):
        with self.progress.lock:
            self.progress.directory.mkdir(parents=True, exist_ok=True)
            self.data.update(updated_at=stamp(), elapsed_seconds=round(time.monotonic() - self.started, 1))
            if self.data["log"]:
                path = Path(self.data["log"])
                self.data["log_bytes"] = path.stat().st_size if path.exists() else 0
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.data, indent=2) + "\n")
            temporary.replace(self.path)
