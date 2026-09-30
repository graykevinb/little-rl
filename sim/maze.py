"""Closed, one-metre grid mazes lowered to zero-thickness scene geometry."""

import math
import random
from dataclasses import dataclass

from sim.scene import TriangleMesh, Vec3, lower_scene


def _integer(value: int, name: str, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _wall_height(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("wall_height must be positive and finite")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError("wall_height must be positive and finite") from None
    if not math.isfinite(result) or result <= 0:
        raise ValueError("wall_height must be positive and finite")
    return result


@dataclass(frozen=True)
class Maze:
    width: int
    height: int
    seed: int
    horizontal_walls: tuple[tuple[bool, ...], ...]
    vertical_walls: tuple[tuple[bool, ...], ...]
    scene: TriangleMesh
    wall_height: float = 2.0

    @property
    def spawn_eye(self) -> Vec3:
        return (0.5, min(0.5, self.wall_height / 2), 0.5)

    @property
    def spawn_target(self) -> Vec3:
        eye = self.spawn_eye
        if self.width > 1 and not self.vertical_walls[0][1]:
            return (1.5, eye[1], 0.5)
        if self.height > 1 and not self.horizontal_walls[1][0]:
            return (0.5, eye[1], 1.5)
        return (1.0, eye[1], 0.5)


def generate_maze(width: int, height: int, seed: int, wall_height: float = 2.0) -> Maze:
    """Carve an iterative randomized DFS spanning tree, retaining every border."""
    width = _integer(width, "width", positive=True)
    height = _integer(height, "height", positive=True)
    seed = _integer(seed, "seed")
    wall_height = _wall_height(wall_height)
    rng = random.Random(seed)
    horizontal = [[True] * width for _ in range(height + 1)]
    vertical = [[True] * (width + 1) for _ in range(height)]
    visited = [[False] * width for _ in range(height)]
    visited[0][0] = True
    stack = [(0, 0)]
    while stack:
        x, z = stack[-1]
        neighbors = [(nx, nz) for nx, nz in ((x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1))
                     if 0 <= nx < width and 0 <= nz < height and not visited[nz][nx]]
        if not neighbors:
            stack.pop()
            continue
        nx, nz = rng.choice(neighbors)
        if nx != x:
            vertical[z][max(x, nx)] = False
        else:
            horizontal[max(z, nz)][x] = False
        visited[nz][nx] = True
        stack.append((nx, nz))

    nodes = [{"type": "quad", "material": "ground",
              "vertices": [(0, 0, 0), (0, 0, height), (width, 0, height), (width, 0, 0)]}]
    for z, row in enumerate(horizontal):
        for x, present in enumerate(row):
            if present:
                nodes.append({"type": "quad", "material": "wall",
                              "vertices": [(x, 0, z), (x + 1, 0, z),
                                           (x + 1, wall_height, z), (x, wall_height, z)]})
    for z, row in enumerate(vertical):
        for x, present in enumerate(row):
            if present:
                nodes.append({"type": "quad", "material": "wall",
                              "vertices": [(x, 0, z), (x, 0, z + 1),
                                           (x, wall_height, z + 1), (x, wall_height, z)]})
    scene = lower_scene({"materials": {
        "ground": {"color": (0.55, 0.55, 0.55), "checker_color": (0.35, 0.35, 0.35)},
        "wall": {"color": (0.75, 0.8, 0.85)},
    }, "nodes": nodes})
    return Maze(width, height, seed, tuple(map(tuple, horizontal)), tuple(map(tuple, vertical)), scene, wall_height)


class MazeGenerator:
    """A private seeded stream whose sequence is independent of batch grouping."""

    def __init__(self, seed: int, width: int, height: int, wall_height: float = 2.0):
        self._rng = random.Random(_integer(seed, "seed"))
        self._width = _integer(width, "width", positive=True)
        self._height = _integer(height, "height", positive=True)
        self._wall_height = _wall_height(wall_height)
        self._index = 0

    def next_batch(self, batch_size: int) -> tuple[Maze, ...]:
        batch_size = _integer(batch_size, "batch_size", positive=True)
        mazes = []
        for _ in range(batch_size):
            # Disjoint integer ranges guarantee uniqueness without a growing seed set.
            seed = (self._index << 64) | self._rng.getrandbits(64)
            self._index += 1
            mazes.append(generate_maze(self._width, self._height, seed, self._wall_height))
        return tuple(mazes)
