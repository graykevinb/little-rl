"""Training-loop client for the interpret dashboard.

Writes one CSV per run under ``interpret/runs`` and, when the Flask server is
up, posts each point so the open chart updates immediately. A down server never
fails training: the CSV is the record, and the server picks it up on the next scan.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent / "runs"
_SLUG = re.compile(r"[^a-z0-9]+")
_COLUMNS = ("step", "loss", "reward", "steps_per_second", "crashes", "cells_explored")


def _slug(name: str) -> str:
    slug = _SLUG.sub("-", name.lower()).strip("-")
    return (slug or "run")[:40]


def _fmt(value: float) -> str:
    return format(float(value), ".8g")


class RunLogger:
    """Append training points. The first three charts use ``step`` as x.

    ``reward`` is the mean return. ``steps_per_second`` is transitions per second.
    ``crashes`` is the episode sum of blocked moves. ``cells_explored`` is the
    mean number of visited cells per agent; each cell is 1 m², so this is also
    the explored area. That pair is a separate chart and is not plotted against steps.
    """

    def __init__(self, name: str, *, runs_dir: Path | None = None,
                 server: str = "http://127.0.0.1:8765", meta: dict | None = None):
        self.name = name
        self.runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
        self.server = server.rstrip("/")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = self._allocate_id(_slug(name))
        self.path = self.runs_dir / f"{self.run_id}.csv"
        self.meta_path = self.runs_dir / f"{self.run_id}.json"
        self.lock_path = self.runs_dir / f"{self.run_id}.lock"
        self._closed = False
        self._online = False
        self._misses = 0
        self._meta = {
            "id": self.run_id,
            "name": name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "running",
            **(meta or {}),
        }
        self.path.write_text(",".join(_COLUMNS) + "\n")
        self._write_meta()
        self.lock_path.write_text(str(os.getpid()))
        self._online = self._probe()

    def log(self, step: int, loss: float, reward: float, steps_per_second: float,
            crashes: float, cells_explored: float) -> None:
        """Append one point. Non-finite values are skipped; training is not interrupted."""
        if self._closed:
            raise RuntimeError("run is closed")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        values = (loss, reward, steps_per_second, crashes, cells_explored)
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            raise TypeError("loss, reward, steps_per_second, crashes, and cells_explored must be real numbers")
        if not all(math.isfinite(value) for value in values):
            return
        line = (
            f"{step},{_fmt(loss)},{_fmt(reward)},{_fmt(steps_per_second)},"
            f"{_fmt(crashes)},{_fmt(cells_explored)}\n"
        )
        with self.path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(line)
            handle.flush()
        point = {
            "step": step,
            "loss": float(loss),
            "reward": float(reward),
            "steps_per_second": float(steps_per_second),
            "crashes": float(crashes),
            "cells_explored": float(cells_explored),
        }
        self._notify(point)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._meta["status"] = "finished"
        self._meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._write_meta()
        self.lock_path.unlink(missing_ok=True)
        self._post_json(f"/api/runs/{self.run_id}/close", {"status": "finished"})

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _allocate_id(self, slug: str) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        base = f"{stamp}-{slug}"
        candidate = base
        index = 2
        while (self.runs_dir / f"{candidate}.csv").exists():
            candidate = f"{base}-{index}"
            index += 1
        return candidate

    def _write_meta(self) -> None:
        temporary = self.meta_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._meta, indent=2) + "\n")
        temporary.replace(self.meta_path)

    def _probe(self) -> bool:
        try:
            with urllib.request.urlopen(self.server + "/api/health", timeout=0.2) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError, TimeoutError):
            return False

    def _notify(self, point: dict) -> None:
        if not self._online:
            self._misses += 1
            if self._misses < 20:
                return
            self._misses = 0
            self._online = self._probe()
            if not self._online:
                return
        if not self._post_json(f"/api/runs/{self.run_id}/points", point):
            self._online = False

    def _post_json(self, path: str, payload: dict) -> bool:
        request = urllib.request.Request(
            self.server + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=0.2) as response:
                return 200 <= response.status < 300
        except (OSError, urllib.error.URLError, TimeoutError):
            return False
