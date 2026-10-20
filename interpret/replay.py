"""Version-1 maze replays: append-only batches.bin and committed index.jsonl.

Topology is bitpacked once per episode; actions use two bits each. A bounded,
lossless batch queue backpressures the producer (never drops episodes). The
writer fsyncs each batch before publishing and fsyncing its index line. Readers
ignore unfinished index lines and uncommitted binary tails after interruption.
Only explicitly enabled recording requires a batch-level device readback.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import threading

import numpy as np

_MAGIC = b"MAZERP01"
_HEADER = struct.Struct("<IIIdB")  # width, height, steps, wall height, heading


def _pack(values, bits):
    values = np.asarray(values, dtype=np.uint8).reshape(-1)
    padded = np.zeros((len(values) + 8 // bits - 1) // (8 // bits) * (8 // bits), dtype=np.uint8)
    padded[:len(values)] = values
    return np.bitwise_or.reduce(padded.reshape(-1, 8 // bits) << np.arange(0, 8, bits, dtype=np.uint8), axis=1).tobytes()


def _unpack(data, count, bits):
    values = np.frombuffer(data, dtype=np.uint8)
    return ((values[:, None] >> np.arange(0, 8, bits, dtype=np.uint8)) & ((1 << bits) - 1)).reshape(-1)[:count].tolist()


class ReplayRecorder:
    """Own a new recording directory; submit [steps, members] host actions.

    submit copies actions to transfer ownership. At most queue_size queued batches
    plus one writing batch are retained. Producer and close surface writer errors.
    close drains queued work and joins the writer, including after training errors.
    One producer is supported; close must not race submit.
    """

    def __init__(self, directory: str | Path, *, queue_size: int = 2):
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        self.directory = Path(directory)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", self.directory.name):
            raise ValueError("recording directory name must be a safe replay ID")
        self.directory.mkdir(parents=True, exist_ok=False)
        self._queue = queue.Queue(maxsize=queue_size)
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="maze-replay-writer", daemon=True)
        self._thread.start()

    def _check(self):
        if self._error is not None:
            raise RuntimeError("replay writer failed") from self._error

    def _put(self, item):
        while True:
            self._check()
            try:
                self._queue.put(item, timeout=0.05)
                self._check()
                return
            except queue.Full:
                pass

    def submit(self, mazes, actions, *, batch: int):
        if self._closed:
            raise RuntimeError("replay recorder is closed")
        self._check()
        values = np.asarray(actions)
        if values.ndim != 2 or values.shape[1] != len(mazes) or not len(mazes):
            raise ValueError("actions must have shape [steps, maze members]")
        if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0) or np.any(values > 3):
            raise ValueError("actions must be integers in [0, 3]")
        # Retain only compact topology and camera metadata, never rendered scenes.
        topology = tuple((maze.width, maze.height, maze.wall_height,
                          1 if maze.spawn_target[0] > maze.spawn_eye[0] else 0,
                          _pack(maze.horizontal_walls, 1), _pack(maze.vertical_walls, 1))
                         for maze in mazes)
        self._put((topology, values.astype(np.uint8, copy=True), int(batch)))

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._put(None)
            finally:
                self._thread.join()
        self._check()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _run(self):
        try:
            with (self.directory / "batches.bin").open("xb") as data, (self.directory / "index.jsonl").open("x") as index:
                data.write(_MAGIC)
                data.flush()
                os.fsync(data.fileno())
                episode_index = 0
                while True:
                    item = self._queue.get()
                    if item is None:
                        return
                    topology, actions, batch = item
                    entries = []
                    for member, (width, height, wall_height, heading, horizontal, vertical) in enumerate(topology):
                        offset = data.tell()
                        data.write(_HEADER.pack(width, height, len(actions), wall_height, heading))
                        data.write(horizontal)
                        data.write(vertical)
                        data.write(_pack(actions[:, member], 2))
                        entries.append(dict(index=episode_index, batch=batch, member=member, steps=len(actions),
                                            width=width, height=height, offset=offset, end=data.tell()))
                        episode_index += 1
                    data.flush()
                    os.fsync(data.fileno())
                    index.write(json.dumps({"version": 1, "episodes": entries}, separators=(",", ":")) + "\n")
                    index.flush()
                    os.fsync(index.fileno())
        except BaseException as error:
            self._error = error


class ReplayReader:
    """Read one committed index snapshot and its episodes from one binary handle."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def __enter__(self):
        self.data = (self.directory / "batches.bin").open("rb")
        try:
            if self.data.read(len(_MAGIC)) != _MAGIC:
                raise ValueError("unsupported replay format")
            self.data_stat = os.fstat(self.data.fileno())
            self.entries = []
            with (self.directory / "index.jsonl").open() as index:
                self.index_stat = os.fstat(index.fileno())
                for line in index:
                    if not line.endswith("\n"):
                        break
                    chunk = json.loads(line)
                    if chunk["version"] != 1:
                        raise ValueError("unsupported replay version")
                    if any(entry["end"] > self.data_stat.st_size for entry in chunk["episodes"]):
                        break
                    self.entries.extend(chunk["episodes"])
            return self
        except BaseException:
            self.data.close()
            raise

    def __exit__(self, *_):
        self.data.close()

    def episode(self, entry):
        offset, end = entry["offset"], entry["end"]
        if not isinstance(offset, int) or not isinstance(end, int) or offset < len(_MAGIC) or end < offset:
            raise ValueError("invalid replay episode bounds")
        if self.data.tell() != offset:
            self.data.seek(offset)
        return _decode_episode(self.data.read(end - offset), entry)

    def summaries(self, start=0):
        return [_episode_summary(self.episode(entry)) for entry in self.entries[start:]]


def read_index(directory: str | Path):
    with ReplayReader(directory) as recording:
        return recording.entries


def public_entry(entry):
    return {key: entry[key] for key in ("index", "batch", "member", "steps", "width", "height")}


def read_episode(directory: str | Path, index: int):
    with ReplayReader(directory) as recording:
        if index < 0 or index >= len(recording.entries):
            raise IndexError(index)
        return recording.episode(recording.entries[index])


def _decode_episode(payload, entry):
    if len(payload) < _HEADER.size:
        raise ValueError("truncated replay episode header")
    width, height, steps, wall_height, heading = _HEADER.unpack_from(payload)
    length = (_HEADER.size + ((height + 1) * width + 7) // 8
              + (height * (width + 1) + 7) // 8 + (steps * 2 + 7) // 8)
    if (width < 1 or height < 1 or heading > 3 or not math.isfinite(wall_height) or wall_height <= 0
            or len(payload) != length or width != entry["width"] or height != entry["height"]
            or steps != entry["steps"]):
        raise ValueError("invalid replay episode payload")
    cursor = _HEADER.size
    def take(count, bits):
        nonlocal cursor
        length = (count * bits + 7) // 8
        result = _unpack(payload[cursor:cursor + length], count, bits)
        cursor += length
        return result
    horizontal = take((height + 1) * width, 1)
    vertical = take(height * (width + 1), 1)
    return {"version": 1, **public_entry(entry), "wall_height": wall_height,
            "horizontal_walls": [[bool(v) for v in horizontal[z * width:(z + 1) * width]] for z in range(height + 1)],
            "vertical_walls": [[bool(v) for v in vertical[z * (width + 1):(z + 1) * (width + 1)]] for z in range(height)],
            "initial": {"x": 0, "z": 0, "heading": heading}, "eye_height": min(.5, wall_height / 2),
            "fov_degrees": 60, "actions": take(steps, 2)}


# Match Float32Array assignment in reconstructEpisode, then sum as JS doubles.
_STEP_REWARD = float(np.float32(-0.001))
_NEW_CELL_REWARD = float(np.float32(1 - 0.001))
_CRASH_REWARD = float(np.float32(-0.001 - 0.05))
_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _episode_summary(episode):
    width, height = episode["width"], episode["height"]
    horizontal, vertical = episode["horizontal_walls"], episode["vertical_walls"]
    x, z, heading = 0, 0, episode["initial"]["heading"]
    visited = {(x, z)}
    episode_return = 0.0
    crashes = 0
    for action in episode["actions"]:
        collision = False
        if action >= 2:
            heading = (heading + (1 if action == 2 else -1)) % 4
        else:
            direction = (heading + (2 if action == 1 else 0)) % 4
            dx, dz = _DIRECTIONS[direction]
            nx, nz = x + dx, z + dz
            wall = (horizontal[z + 1][x] if direction == 0 else vertical[z][x + 1] if direction == 1
                    else horizontal[z][x] if direction == 2 else vertical[z][x])
            collision = not (0 <= nx < width and 0 <= nz < height and not wall)
            if not collision:
                x, z = nx, nz
        first_visit = (x, z) not in visited
        if first_visit:
            visited.add((x, z))
        crashes += collision
        episode_return += _NEW_CELL_REWARD if first_visit else _CRASH_REWARD if collision else _STEP_REWARD
    return {"index": episode["index"], "episode_return": episode_return,
            "cells_explored": len(visited), "crashes": crashes, "steps": len(episode["actions"])}


def main():
    """Record deterministic CPU MazeDynamics episodes without policy training."""
    from tinygrad import Tensor, dtypes
    from sim.dynamics import MazeDynamics
    from sim.maze import MazeGenerator

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--maze", nargs=2, type=int, default=(8, 8))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(*args.maze, args.episodes, args.steps) <= 0:
        parser.error("maze dimensions, episodes and steps must be positive")
    generator = MazeGenerator(args.seed, *args.maze)
    rng = np.random.default_rng(args.seed)
    with ReplayRecorder(args.directory) as recorder:
        for episode in range(args.episodes):
            mazes = generator.next_batch(1)
            dynamics = MazeDynamics(mazes, "CPU")
            actions = rng.integers(0, 4, size=(args.steps, 1), dtype=np.uint8)
            for action in actions:
                dynamics.step(Tensor(action.astype(np.int32), device="CPU", dtype=dtypes.int32))
            recorder.submit(mazes, actions, batch=episode)
    print(f"Recorded {args.episodes} CPU episodes to {args.directory}")


if __name__ == "__main__":
    main()
