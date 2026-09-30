"""Device-resident cell motion, exploration rewards, and renderer camera frames."""

from collections.abc import Sequence

from tinygrad import Device, Tensor, TinyJit, dtypes

from sim.maze import Maze


FORWARD = 0
BACKWARD = 1
TURN_LEFT = 2
TURN_RIGHT = 3


class MazeDynamics:
    """One persistent GPU state buffer per quantity, with immutable maze topology.

    Heading 0/1/2/3 points along +z/+x/-z/-x. Left increments heading and
    right decrements it: the renderer's right vector is cross(forward, up).
    Initial headings match each maze's spawn_target; the spawn is already visited.

    The JIT functions are pure: they receive current state buffers explicitly,
    and step() commits their realized results outside capture. No Python state
    mutation is hidden inside replay. Returned rewards, collisions, and cameras
    reuse JIT output storage; consume or clone them before the next matching call.
    Instances are not reentrant. All host topology work happens at construction.
    """

    def __init__(self, mazes: Sequence[Maze], device: str):
        mazes = tuple(mazes)
        if not mazes or not all(isinstance(maze, Maze) for maze in mazes):
            raise ValueError("mazes must be a nonempty sequence of Maze values")
        self.width, self.height = mazes[0].width, mazes[0].height
        if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0
               for size in (self.width, self.height)):
            raise ValueError("Maze dimensions must be positive integers")
        if any((maze.width, maze.height) != (self.width, self.height) for maze in mazes):
            raise ValueError("All mazes must have the same dimensions")
        for maze in mazes:
            for walls, rows, columns in ((maze.horizontal_walls, self.height + 1, self.width),
                                         (maze.vertical_walls, self.height, self.width + 1)):
                if len(walls) != rows or any(len(row) != columns for row in walls):
                    raise ValueError("Wall tables must match the maze dimensions")
                if any(not isinstance(present, bool) for row in walls for present in row):
                    raise ValueError("Wall tables must contain booleans")

        self.device = Device.canonicalize(device)
        self.batch_size = len(mazes)
        cells = self.width * self.height
        # Cell-major, then heading-major: +z, +x, -z, -x. Each edge is read
        # from its exact shared wall, rather than inferred from rendered triangles.
        walls = [[present for z in range(self.height) for x in range(self.width)
                  for present in (maze.horizontal_walls[z + 1][x], maze.vertical_walls[z][x + 1],
                                  maze.horizontal_walls[z][x], maze.vertical_walls[z][x])]
                 for maze in mazes]
        self._walls = Tensor(walls, device=self.device, dtype=dtypes.bool).realize()
        self._eye_height = Tensor([maze.spawn_eye[1] for maze in mazes],
                                  device=self.device, dtype=dtypes.float32).realize()
        self._cells = Tensor.arange(cells, dtype=dtypes.int32).to(self.device).reshape(1, cells).realize()
        headings = [1 if maze.spawn_target[0] > maze.spawn_eye[0] else 0 for maze in mazes]
        self.x = Tensor.zeros(self.batch_size, device=self.device, dtype=dtypes.int32).realize()
        self.z = Tensor.zeros(self.batch_size, device=self.device, dtype=dtypes.int32).realize()
        self.heading = Tensor(headings, device=self.device, dtype=dtypes.int32).realize()
        self.visited = Tensor.empty(self.batch_size, cells, device=self.device, dtype=dtypes.bool)
        self.visited.assign((self._cells == 0).expand(self.batch_size, cells)).realize()
        self._transition = TinyJit(self._next_state)
        self._camera_frame = TinyJit(self._make_cameras)

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor]:
        """Apply one batched action; return realized float32 rewards and bool collisions.

        Forward/backward attempt an adjacent one-metre cell-centre transition.
        Blocked moves preserve position and heading; turns rotate in place.
        Reward is first accepted visit - 0.001 - 0.05 * blocked movement.
        """
        if (not isinstance(actions, Tensor) or actions.shape != (self.batch_size,)
                or actions.dtype != dtypes.int32 or actions.device != self.device):
            raise ValueError(f"Actions must be int32 ({self.batch_size},) on {self.device}")
        next_x, next_z, next_heading, next_visited, rewards, collisions = self._transition(
            actions, self.x, self.z, self.heading, self.visited)
        # Every result is materialized before touching any persistent input. This
        # also prevents a pending reward gather from observing the updated bitmap.
        self.x.assign(next_x)
        self.z.assign(next_z)
        self.heading.assign(next_heading)
        self.visited.assign(next_visited)
        self.x.realize(self.z, self.heading, self.visited)
        return rewards, collisions

    def _next_state(self, actions: Tensor, x: Tensor, z: Tensor, heading: Tensor,
                    visited: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        movement = (actions == FORWARD) | (actions == BACKWARD)
        direction = (actions == BACKWARD).where((heading + 2) % 4, heading)
        dx = (direction == 1).cast(dtypes.int32) - (direction == 3).cast(dtypes.int32)
        dz = (direction == 0).cast(dtypes.int32) - (direction == 2).cast(dtypes.int32)
        candidate_x, candidate_z = x + dx, z + dz
        within = ((candidate_x >= 0) & (candidate_x < self.width)
                  & (candidate_z >= 0) & (candidate_z < self.height))
        wall_index = ((z * self.width + x) * 4 + direction).unsqueeze(1)
        blocked = self._walls.gather(1, wall_index).reshape(self.batch_size)
        accepted = movement & within & ~blocked
        collisions = movement & ~accepted
        next_x, next_z = accepted.where(candidate_x, x), accepted.where(candidate_z, z)
        next_heading = (heading + (actions == TURN_LEFT).cast(dtypes.int32)
                        + 3 * (actions == TURN_RIGHT).cast(dtypes.int32)) % 4
        # Gather only the accepted cell or the unchanged current cell. Even a
        # missing border wall cannot wrap a negative index or reach another row.
        cell_index = (next_z * self.width + next_x).unsqueeze(1)
        first_visit = accepted & ~visited.gather(1, cell_index).reshape(self.batch_size)
        next_visited = visited | (accepted.unsqueeze(1) & (self._cells == cell_index))
        rewards = first_visit.cast(dtypes.float32) - 0.001 - collisions.cast(dtypes.float32) * 0.05
        next_x.realize(next_z, next_heading, next_visited, rewards, collisions)
        return next_x, next_z, next_heading, next_visited, rewards, collisions

    def cameras(self) -> Tensor:
        """Return contiguous realized float32 (B, 4, 3) eye/right/up/forward frames."""
        return self._camera_frame(self.x, self.z, self.heading)

    def _make_cameras(self, x: Tensor, z: Tensor, heading: Tensor) -> Tensor:
        fx = (heading == 1).cast(dtypes.float32) - (heading == 3).cast(dtypes.float32)
        fz = (heading == 0).cast(dtypes.float32) - (heading == 2).cast(dtypes.float32)
        zero, one = fx.const_like(0.0), fx.const_like(1.0)
        eye = Tensor.stack(x.cast(dtypes.float32) + 0.5, self._eye_height,
                           z.cast(dtypes.float32) + 0.5, dim=1)
        right = Tensor.stack(-fz, zero, fx, dim=1)
        up = Tensor.stack(zero, one, zero, dim=1)
        forward = Tensor.stack(fx, zero, fz, dim=1)
        return Tensor.stack(eye, right, up, forward, dim=1).contiguous().realize()
