"""Serialize training and GPU verification across checkouts on this machine."""

import fcntl
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def training_lock():
    path = Path.home() / ".omp" / "locks" / "rl-robot-training.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
