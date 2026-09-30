"""GPU-only observations and complete-episode rollout storage."""

from dataclasses import dataclass

from tinygrad import Tensor, TinyJit, dtypes

from sim.dynamics import MazeDynamics
from sim.environments import MazeBatch
from train.learner import Learner


def grayscale(rgb: Tensor) -> Tensor:
    """Convert renderer RGB8 to normalized NCHW luminance on the same device.

    Copy observations into rollout storage before the renderer is called again.
    No CPU readback, resize or image codec is involved.
    """
    rgb = rgb.cast(dtypes.float32)
    luminance = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) / 255.0
    return luminance.unsqueeze(1).contiguous().realize()


@dataclass(frozen=True)
class Rollout:
    observations: Tensor
    actions: Tensor
    rewards: Tensor
    collisions: Tensor


def collect_rollout(batch: MazeBatch, dynamics: MazeDynamics, learner: Learner, episode_length: int) -> Rollout:
    """Collect one terminal episode per agent; weights stay fixed throughout.

    Capture camera, rendering, inference, motion and state commits together.
    Copy reusable JIT outputs into episode storage before the next replay.
    """
    if isinstance(episode_length, bool) or not isinstance(episode_length, int) or episode_length <= 0:
        raise ValueError("episode_length must be a positive integer")
    if (batch.renderer.width, batch.renderer.height) != (64, 64):
        raise ValueError("Training requires a 64x64 renderer")
    size, device = len(batch.mazes), batch.renderer.device
    observations = Tensor.empty(episode_length, size, 1, 64, 64, device=device, dtype=dtypes.float32).realize()
    actions = Tensor.empty(episode_length, size, device=device, dtype=dtypes.int32).realize()
    rewards = Tensor.empty(episode_length, size, device=device, dtype=dtypes.float32).realize()
    collisions = Tensor.zeros(size, device=device, dtype=dtypes.int32).realize()
    hidden, cell = learner.model.initial_state(size)
    previous_actions = Tensor.full((size,), -1, device=device, dtype=dtypes.int32).realize()
    previous_rewards = Tensor.zeros(size, device=device).realize()
    def advance():
        cameras = dynamics._make_cameras(dynamics.x, dynamics.z, dynamics.heading)
        observation = grayscale(batch.renderer._trace(cameras))
        action, (next_hidden, next_cell) = learner.sample(
            observation, (hidden, cell), previous_actions, previous_rewards)
        x, z, heading, visited, reward, collided = dynamics._next_state(
            action, dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)
        # Consume the old recurrent/environment state before committing any buffer.
        Tensor.realize(x, z, heading, visited, reward, collided, next_hidden, next_cell)
        hidden.assign(next_hidden)
        cell.assign(next_cell)
        previous_actions.assign(action)
        previous_rewards.assign(reward)
        dynamics.x.assign(x)
        dynamics.z.assign(z)
        dynamics.heading.assign(heading)
        dynamics.visited.assign(visited)
        collisions.assign(collisions + collided.cast(dtypes.int32))
        Tensor.realize(dynamics.x, dynamics.z, dynamics.heading, dynamics.visited, collisions,
                       hidden, cell, previous_actions, previous_rewards)
        return observation, action, reward

    advance_jit = TinyJit(advance)
    for step in range(episode_length):
        observation, action, reward = advance_jit()
        if device.split(":")[0] == "METAL" and advance_jit.cnt == 2:
            from sim.metal_replay import _enable_queued_replay

            _enable_queued_replay(advance_jit)
        Tensor.realize(observations[step].assign(observation),
                       actions[step].assign(action), rewards[step].assign(reward))
    return Rollout(observations, actions, rewards, collisions)
