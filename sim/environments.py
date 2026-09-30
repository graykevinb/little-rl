"""On-demand maze observation batches; no scene files or training policy required."""

from dataclasses import dataclass

from tinygrad import Tensor

from sim.maze import Maze, MazeGenerator
from sim.renderer import BatchedRayTracer


@dataclass(frozen=True)
class MazeBatch:
    """One geometry generation with dynamic cameras and reusable GPU observations.

    Retaining this object retains its renderer/geometry. Render output aliases JIT
    storage: consume or clone observations before rendering again.
    """

    mazes: tuple[Maze, ...]
    renderer: BatchedRayTracer
    cameras: Tensor

    def render(self, cameras: Tensor | None = None) -> Tensor:
        """Return device-resident RGB8 (B, H, W, 3) observations."""
        return self.renderer.render(self.cameras if cameras is None else cameras)


class MazeEnvironments:
    """Training-facing seeded stream. Request next_batch(B) to replace all worlds.

    Geometry is fixed within a batch, so replacement constructs fresh BVHs and
    JIT capture rather than replaying kernels bound to stale geometry. The provider
    retains only the current batch; callers control the lifetime of older batches.
    This API supplies scenes/cameras/observations, not dynamics, rewards or a policy.
    """

    def __init__(self, *, seed: int, grid_width: int, grid_height: int,
                 wall_height: float = 2.0, width: int = 128, height: int = 128,
                 fov_degrees: float = 60.0, device: str | None = None,
                 intersection: str = "auto", precision: str = "fp32"):
        self.generator = MazeGenerator(seed, grid_width, grid_height, wall_height)
        self._renderer_options = dict(width=width, height=height, fov_degrees=fov_degrees,
                                      device=device, intersection=intersection, precision=precision)
        self.current: MazeBatch | None = None

    def next_batch(self, batch_size: int) -> MazeBatch:
        """Generate the next independent mazes, upload geometry, and reset cameras.

        Seeds are sequence-based, independent of how requests group environments.
        Synchronize old work before replacing the provider's renderer reference.
        """
        mazes = self.generator.next_batch(batch_size)
        if self.current is not None:
            self.current.renderer.synchronize()
        renderer = BatchedRayTracer(scenes=tuple(maze.scene for maze in mazes), **self._renderer_options)
        cameras = renderer.camera(eyes=tuple(maze.spawn_eye for maze in mazes),
                                  targets=tuple(maze.spawn_target for maze in mazes))
        batch = MazeBatch(mazes, renderer, cameras)
        self.current = batch
        return batch
