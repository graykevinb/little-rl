"""GPU-only observations and fixed-horizon rollout storage."""

from dataclasses import dataclass

from tinygrad import Tensor, dtypes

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
    bootstrap_observations: Tensor
    collisions: Tensor


def collect_rollout(batch: MazeBatch, dynamics: MazeDynamics, learner: Learner, horizon: int) -> Rollout:
    """Collect all agents for one time-limit batch without reading device data.

    The starting cell is already visited. Every observation precedes its action;
    the bootstrap observation follows the final action. Persistent rollout buffers
    prevent renderer/inference JIT output reuse from corrupting training data.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if (batch.renderer.width, batch.renderer.height) != (64, 64):
        raise ValueError("Training requires a 64x64 renderer")
    size, device = len(batch.mazes), batch.renderer.device
    observations = Tensor.empty(horizon, size, 1, 64, 64, device=device, dtype=dtypes.float32).realize()
    actions = Tensor.empty(horizon, size, device=device, dtype=dtypes.int32).realize()
    rewards = Tensor.empty(horizon, size, device=device, dtype=dtypes.float32).realize()
    collisions = Tensor.zeros(size, device=device, dtype=dtypes.int32).realize()
    # JIT accepts real buffers, not contiguous-looking slices of the time axis.
    # Reuse one action input buffer rather than allocating a clone each timestep.
    action_input = Tensor.empty(size, device=device, dtype=dtypes.int32).realize()
    for step in range(horizon):
        observation = grayscale(batch.render(dynamics.cameras()))
        observations[step].assign(observation).realize()
        action_input.assign(learner.sample(observations[step])).realize()
        actions[step].assign(action_input).realize()
        reward, collided = dynamics.step(action_input)
        rewards[step].assign(reward).realize()
        collisions.assign(collisions + collided.cast(dtypes.int32)).realize()
    bootstrap = grayscale(batch.render(dynamics.cameras()))
    return Rollout(observations, actions, rewards, bootstrap, collisions)
