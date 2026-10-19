"""GPU-only observations and complete-episode rollout storage."""

from copy import copy
from dataclasses import dataclass

from tinygrad import Context, Tensor, TinyJit, dtypes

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


class _EpisodeRollout:
    """Structural workload cache; all world tensors are explicit replay inputs.

    Reuse the renderer/dynamics mathematics, not their world-bound JITs. Step
    storage belongs to this workspace; whole-buffer commits to caller-owned
    destinations are captured too. No capture-time return Tensor escapes.
    """

    _render_fields = ("rays", "v0", "e1", "e2", "det_epsilon", "normals",
                      "colors", "checker_colors", "checker_scale")
    _bvh_fields = ("geometry", "bounds", "nodes", "triangle_ids", "scene_nodes")

    @classmethod
    def world_inputs(cls, renderer, dynamics):
        fields = cls._render_fields if renderer._triangle_offsets[-1] else ("rays",)
        tensors = [getattr(renderer, name) for name in fields]
        tensors.extend((dynamics._walls, dynamics._eye_height))
        if renderer.bvh is not None:
            capacity = max(1, 2 * renderer._triangle_offsets[-1])
            for name in cls._bvh_fields:
                tensor = getattr(renderer.bvh, name)
                if name in ("bounds", "nodes"):
                    # SAH node counts vary; scene_nodes excludes the padding.
                    # This preparation remains outside episode replay.
                    tensor = tensor.pad(((0, capacity - tensor.shape[0]), (0, 0))).contiguous().realize()
                tensors.append(tensor)
        return tuple(tensors)

    def __init__(self, renderer, dynamics, learner, episode_length):
        self.renderer, self.dynamics = copy(renderer), copy(dynamics)
        del self.renderer._render
        del self.dynamics._transition
        del self.dynamics._camera_frame
        if renderer.bvh is not None:
            self.renderer.bvh = copy(renderer.bvh)
        fields = self._render_fields if renderer._triangle_offsets[-1] else ("rays",)
        self._world_bindings = [(self.renderer, name) for name in fields]
        self._world_bindings.extend(((self.dynamics, "_walls"), (self.dynamics, "_eye_height")))
        if renderer.bvh is not None:
            self._world_bindings.extend((self.renderer.bvh, name) for name in self._bvh_fields)
        for name in ("x", "z", "heading", "visited"):
            setattr(self.dynamics, name, Tensor.empty_like(getattr(dynamics, name)).realize())
        self.learner, self.episode_length = learner, episode_length
        size, device = dynamics.batch_size, renderer.device
        self.hidden, self.cell = learner.model.initial_state(size)
        self.previous_actions = Tensor.empty(size, device=device, dtype=dtypes.int32).realize()
        self.previous_rewards = Tensor.empty(size, device=device, dtype=dtypes.float32).realize()
        self.observations = Tensor.empty(episode_length, size, 1, 64, 64, device=device, dtype=dtypes.float32).realize()
        self.actions = Tensor.empty(episode_length, size, device=device, dtype=dtypes.int32).realize()
        self.rewards = Tensor.empty(episode_length, size, device=device, dtype=dtypes.float32).realize()
        self.collisions = Tensor.empty(size, device=device, dtype=dtypes.int32).realize()
        self.execute = TinyJit(self._episode)

    def _episode(self, world_inputs, state_buffers, output_buffers):
        # TinyJit parameterizes the pre-call input BUFFER identities. Bind the
        # actual read-only inputs while constructing warmup/capture, rather
        # than copying geometry through mutable closed-over Tensor wrappers.
        for (owner, name), source in zip(self._world_bindings, world_inputs, strict=True):
            setattr(owner, name, source)
        dynamics = self.dynamics
        current_state = (dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)
        Tensor.realize(
            *(target.assign(source) for target, source in zip(current_state, state_buffers, strict=True)),
            self.hidden.assign(Tensor.zeros_like(self.hidden)),
            self.cell.assign(Tensor.zeros_like(self.cell)),
            self.previous_actions.assign(Tensor.full_like(self.previous_actions, -1)),
            self.previous_rewards.assign(Tensor.zeros_like(self.previous_rewards)),
            self.collisions.assign(Tensor.zeros_like(self.collisions)))
        for step in range(self.episode_length):
            cameras = dynamics._make_cameras(dynamics.x, dynamics.z, dynamics.heading)
            observation = grayscale(self.renderer._trace(cameras))
            action, (next_hidden, next_cell) = self.learner.sample(
                observation, (self.hidden, self.cell), self.previous_actions, self.previous_rewards)
            x, z, heading, visited, reward, collided = dynamics._next_state(
                action, dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)
            next_collisions = self.collisions + collided.cast(dtypes.int32)
            # Complete old-state reads and consume reusable outputs before
            # committing state or invoking the next sample.
            Tensor.realize(x, z, heading, visited, reward, action, observation,
                           next_hidden, next_cell, next_collisions)
            Tensor.realize(self.observations[step].assign(observation),
                           self.actions[step].assign(action), self.rewards[step].assign(reward))
            Tensor.realize(dynamics.x.assign(x), dynamics.z.assign(z),
                           dynamics.heading.assign(heading), dynamics.visited.assign(visited),
                           self.hidden.assign(next_hidden), self.cell.assign(next_cell),
                           self.previous_actions.assign(action), self.previous_rewards.assign(reward),
                           self.collisions.assign(next_collisions))
        # Do not view-assign dynamic input destinations: Tensor.assign rewrites
        # every live alias of a view's root. Whole-buffer writes use temporary
        # wrappers, leaving the caller's public Tensor graphs out of capture.
        sources = (*current_state, self.observations, self.actions, self.rewards, self.collisions)
        Tensor.realize(*(Tensor(target.uop).assign(source)
                         for target, source in zip((*state_buffers, *output_buffers), sources, strict=True)))


def collect_rollout(batch: MazeBatch, dynamics: MazeDynamics, learner: Learner, episode_length: int) -> Rollout:
    """Replay a complete episode; return independent device-resident storage.

    Scene/BVH construction, variable-node padding, input realization and backing
    destination allocation remain outside capture. All step storage, resets and
    final whole-buffer copies execute inside capture. The copies are necessary
    for retaining outputs across episodes; never return TinyJit's fixed ret.
    """
    if isinstance(episode_length, bool) or not isinstance(episode_length, int) or episode_length <= 0:
        raise ValueError("episode_length must be a positive integer")
    renderer = batch.renderer
    if (renderer.width, renderer.height) != (64, 64):
        raise ValueError("Training requires a 64x64 renderer")
    size, device = len(batch.mazes), renderer.device
    key = (episode_length, size, dynamics.width, dynamics.height, device,
           renderer.precision, renderer.intersection, renderer._triangle_offsets)
    with Context(DEV=device, TRAINING=0, TRACEMETA=0):
        world_inputs = _EpisodeRollout.world_inputs(renderer, dynamics)
        if key not in learner._rollout_episodes:
            learner._rollout_episodes[key] = _EpisodeRollout(renderer, dynamics, learner, episode_length)
        episode = learner._rollout_episodes[key]
        outputs = (
            Tensor.empty(episode_length, size, 1, 64, 64, device=device, dtype=dtypes.float32),
            Tensor.empty(episode_length, size, device=device, dtype=dtypes.int32),
            Tensor.empty(episode_length, size, device=device, dtype=dtypes.float32),
            Tensor.empty(size, device=device, dtype=dtypes.int32))
        state = (dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)
        Tensor.realize(*world_inputs, *state, *outputs)
        public_buffers = (*state, *outputs)
        # Match metric_destination's explicit allocation: realize() skips
        # BUFFER identities even when unbacked. _prepare_jit_inputs filters out
        # bases with realized is None before _episode's destination stores run;
        # jit_lower parameterizes only that filtered pre-call list. Allocate
        # every writable caller buffer now, without an eager fill/copy kernel.
        for tensor in public_buffers:
            tensor.uop.buffer.ensure_allocated()
        # Preserve concrete public buffer graphs across capture's global alias
        # rewrites. Restoring wrappers neither allocates nor copies device data;
        # the captured commits above have already written these buffers.
        identities = tuple(tensor.uop for tensor in public_buffers)
        episode.execute(world_inputs, state, outputs)
        for tensor, identity in zip(public_buffers, identities, strict=True):
            tensor.uop = identity
        if device.split(":")[0] == "METAL" and episode.execute.cnt == 2:
            from sim.metal_replay import _enable_queued_replay

            _enable_queued_replay(episode.execute)
        return Rollout(*outputs)
