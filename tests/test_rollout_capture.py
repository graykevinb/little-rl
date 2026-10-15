"""Consumer-visible fresh-world, real-policy and rollout-to-learning replay regressions.

Controller execution only, under the shared training lock with JIT=2/JITBEAM=2.
Small scenes cover ownership and transitions, not production throughput.
"""

import math
import unittest

from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters

from sim.dynamics import MazeDynamics
from sim.environments import MazeEnvironments
from train.learner import ActorCritic, Learner
from train.rollout import Rollout, collect_rollout, grayscale
from tests.test_learning_capture import reference_episode as reference_learning_episode


def devices():
    return ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def world(device, episode):
    # Change topology, wall/camera height and rays, not the structural workload.
    environments = MazeEnvironments(seed=907 + episode, grid_width=3, grid_height=3,
                                    wall_height=0.6 + 0.2 * episode, width=64, height=64,
                                    fov_degrees=50.0 + 5.0 * episode, device=device)
    return environments.next_batch(2)


def reference_episode(batch, dynamics, learner, length):
    """Step-by-step eager collection using unchanged renderer/policy/dynamics."""
    size, device = dynamics.batch_size, dynamics.device
    hidden, cell = learner.model.initial_state(size)
    previous_actions = Tensor.full((size,), -1, device=device, dtype=dtypes.int32).realize()
    previous_rewards = Tensor.zeros(size, device=device).realize()
    collisions = Tensor.zeros(size, device=device, dtype=dtypes.int32).realize()
    observations, actions, rewards = [], [], []
    for _ in range(length):
        observation = grayscale(batch.renderer._trace(dynamics._make_cameras(
            dynamics.x, dynamics.z, dynamics.heading)))
        action, (hidden, cell) = learner.sample(observation, (hidden, cell), previous_actions, previous_rewards)
        next_x, next_z, next_heading, next_visited, reward, collided = dynamics._next_state(
            action, dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)
        # Retain reference values before subsequent renderer/sample calls.
        observations.append(observation.clone().realize())
        actions.append(action.clone().realize())
        rewards.append(reward.clone().realize())
        collisions = (collisions + collided.cast(dtypes.int32)).realize()
        Tensor.realize(dynamics.x.assign(next_x), dynamics.z.assign(next_z),
                       dynamics.heading.assign(next_heading), dynamics.visited.assign(next_visited))
        previous_actions, previous_rewards = action, reward
    return Rollout(Tensor.stack(*observations).realize(), Tensor.stack(*actions).realize(),
                   Tensor.stack(*rewards).realize(), collisions)


def set_recurrent_transition_policy(model, device, initial_action, later_action):
    # Constant real LSTM gates: hidden[0] is approximately .182, .258,
    # .292, ... . The 230/1000 threshold lies between the first two states.
    # Multiplying logits by four makes the alternative underflow in FP32.
    model.memory.weight.assign(Tensor.zeros_like(model.memory.weight)).realize()
    model.memory.bias.assign(Tensor.cat(Tensor.zeros(512, device=device),
                                       Tensor.ones(256, device=device),
                                       Tensor.zeros(256, device=device))).realize()
    weights = [[0.0] * 256 for _ in range(4)]
    weights[later_action][0] = 4000.0
    biases = [-4000.0] * 4
    biases[initial_action], biases[later_action] = 920.0, 0.0
    model.policy.weight.assign(Tensor(weights, device=device)).realize()
    model.policy.bias.assign(Tensor(biases, device=device)).realize()


def set_feedback_reset_policy(model, device, initial_action, later_action):
    # Candidate gate[0]: 1 - 2*sum(previous action one-hot)
    # + 2000*previous reward + 4*hidden[0]. Fresh feedback/state yields a
    # positive first hidden; fully visited worlds yield negative later hidden.
    model.memory.weight.assign(Tensor.zeros_like(model.memory.weight)).realize()
    model.memory.bias.assign(Tensor.cat(Tensor.zeros(512, device=device),
                                       Tensor.ones(256, device=device),
                                       Tensor.zeros(256, device=device))).realize()
    model.memory.weight[512, 128:132].assign(Tensor.full((4,), -2.0, device=device)).realize()
    model.memory.weight[512, 132].assign(2000.0).realize()
    model.memory.weight[512, 133].assign(4.0).realize()
    weights = [[0.0] * 256 for _ in range(4)]
    weights[initial_action][0] = 4000.0
    biases = [-4000.0] * 4
    biases[initial_action], biases[later_action] = 0.0, 0.0
    model.policy.weight.assign(Tensor(weights, device=device)).realize()
    model.policy.bias.assign(Tensor(biases, device=device)).realize()


def supply_non_spawn_state(dynamics, round_index):
    size, device = dynamics.batch_size, dynamics.device
    Tensor.realize(
        dynamics.x.assign(Tensor([dynamics.width - 1 - environment for environment in range(size)],
                                 device=device, dtype=dtypes.int32)),
        dynamics.z.assign(Tensor([dynamics.height - 1 - environment for environment in range(size)],
                                 device=device, dtype=dtypes.int32)),
        dynamics.heading.assign(Tensor([(2 + round_index + environment) % 4 for environment in range(size)],
                                       device=device, dtype=dtypes.int32)),
        # Fully explored caller state detects accidental spawn-bitmap resets.
        dynamics.visited.assign(Tensor.ones(size, dynamics.width * dynamics.height,
                                            device=device, dtype=dtypes.bool)))


def public_tensors(rollout, dynamics):
    return (rollout.observations, rollout.actions, rollout.rewards, rollout.collisions,
            dynamics.x, dynamics.z, dynamics.heading, dynamics.visited)


class RolloutCaptureTests(unittest.TestCase):
    def assert_episode_equal(self, actual, expected, actual_dynamics, expected_dynamics, label):
        names = ("observations", "actions", "rewards", "collisions", "x", "z", "heading", "visited")
        for name, value, reference in zip(names, public_tensors(actual, actual_dynamics),
                                         public_tensors(expected, expected_dynamics), strict=True):
            self.assertEqual(value.shape, reference.shape, f"{label} {name} shape")
            self.assertEqual(value.dtype, reference.dtype, f"{label} {name} dtype")
            self.assertEqual(value.flatten().tolist(), reference.flatten().tolist(), f"{label} {name}")

    def assert_tensor_close(self, actual, expected, label, atol=3e-6):
        self.assertEqual(actual.shape, expected.shape, label)
        self.assertEqual(actual.dtype, expected.dtype, label)
        for index, (value, reference) in enumerate(zip(actual.flatten().tolist(), expected.flatten().tolist(), strict=True)):
            self.assertTrue(math.isfinite(value) and math.isfinite(reference), f"{label} element {index} nonfinite")
            self.assertLessEqual(abs(value - reference), atol + 3e-4 * abs(reference),
                                 f"{label} element {index}: actual={value}, expected={reference}")

    def test_fresh_worlds_recurrent_resets_parameter_changes_and_retained_outputs(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(701)
                learner = Learner(ActorCritic(device))
                retained = []
                # Warmup, capture, two changing-world replays; change policy too.
                modes = ((0, 1), (0, 1), (2, 3), (0, 1))
                for episode, (initial_action, later_action) in enumerate(modes):
                    with self.subTest(episode=episode):
                        set_recurrent_transition_policy(learner.model, device, initial_action, later_action)
                        batch = world(device, episode)
                        dynamics, reference = MazeDynamics(batch.mazes, device), MazeDynamics(batch.mazes, device)
                        expected = reference_episode(batch, reference, learner, 6)
                        before = [parameter.data().tobytes() for parameter in get_parameters(learner.model)]
                        actual = collect_rollout(batch, dynamics, learner, 6)
                        self.assert_episode_equal(actual, expected, dynamics, reference, f"episode {episode}")
                        self.assertEqual(actual.actions.tolist(), [[initial_action] * 2] + [[later_action] * 2] * 5)
                        self.assertEqual([parameter.data().tobytes() for parameter in get_parameters(learner.model)], before)
                        tensors = public_tensors(actual, dynamics)
                        retained.append((tensors, [tensor.data().tobytes() for tensor in tensors]))
                        for saved, snapshots in retained:
                            for index, (tensor, snapshot) in enumerate(zip(saved, snapshots, strict=True)):
                                self.assertEqual(tensor.data().tobytes(), snapshot,
                                                 f"episode {episode} retained tensor {index}")

    def test_interleaved_workloads_consume_non_spawn_state_reset_feedback_and_retain_outputs(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(757)
                learner = Learner(ActorCritic(device))
                retained = []
                # Warm A/B, capture A/B, replay A/B twice with fresh worlds/weights.
                workloads = ((3, 3, 2, 6), (2, 3, 1, 4))
                for round_index in range(4):
                    for key_index, (width, height, size, length) in enumerate(workloads):
                        episode = 2 * round_index + key_index
                        with self.subTest(episode=episode, workload=(width, height, size, length)):
                            initial_action, later_action = ((0, 1) if (round_index + key_index) % 2 == 0 else (2, 3))
                            set_feedback_reset_policy(learner.model, device, initial_action, later_action)
                            environments = MazeEnvironments(
                                seed=1009 + episode, grid_width=width, grid_height=height,
                                wall_height=0.6 + 0.1 * episode, width=64, height=64,
                                fov_degrees=48.0 + episode, device=device)
                            batch = environments.next_batch(size)
                            dynamics = MazeDynamics(batch.mazes, device)
                            reference = MazeDynamics(batch.mazes, device)
                            supply_non_spawn_state(dynamics, round_index)
                            supply_non_spawn_state(reference, round_index)
                            expected = reference_episode(batch, reference, learner, length)
                            before = [parameter.data().tobytes() for parameter in get_parameters(learner.model)]
                            actual = collect_rollout(batch, dynamics, learner, length)
                            label = f"interleaved episode {episode} workload {(width, height, size, length)}"
                            self.assert_episode_equal(actual, expected, dynamics, reference, label)
                            self.assertEqual(actual.actions.tolist(),
                                             [[initial_action] * size] + [[later_action] * size] * (length - 1), label)
                            self.assertEqual(dynamics.visited.tolist(), [[True] * (width * height)] * size, label)
                            self.assertEqual([parameter.data().tobytes() for parameter in get_parameters(learner.model)], before)
                            tensors = public_tensors(actual, dynamics)
                            retained.append((tensors, [tensor.data().tobytes() for tensor in tensors]))
                            for retained_episode, (saved, snapshots) in enumerate(retained):
                                for index, (tensor, snapshot) in enumerate(zip(saved, snapshots, strict=True)):
                                    self.assertEqual(tensor.data().tobytes(), snapshot,
                                                     f"{label} retained episode {retained_episode} tensor {index}")

    def test_stochastic_real_policy_matches_eager_random_progression_across_episode_replays(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                runs = []
                # Reset random stream only between independent runs, not episodes.
                for captured in (True, False):
                    Tensor.manual_seed(733)
                    learner = Learner(ActorCritic(device))
                    episodes, snapshots = [], []
                    for episode in range(4):
                        learner.model.policy.bias.assign(Tensor(
                            [0.1 * episode, -0.07 * episode, 0.03 * episode, -0.02 * episode],
                            device=device)).realize()
                        batch = world(device, episode)
                        dynamics = MazeDynamics(batch.mazes, device)
                        rollout = (collect_rollout(batch, dynamics, learner, 8) if captured else
                                   reference_episode(batch, dynamics, learner, 8))
                        episodes.append((rollout, dynamics))
                        snapshots.append([tensor.data().tobytes() for tensor in public_tensors(rollout, dynamics)])
                        for (saved, saved_dynamics), snapshot in zip(episodes, snapshots, strict=True):
                            for index, (tensor, contents) in enumerate(zip(public_tensors(saved, saved_dynamics),
                                                                          snapshot, strict=True)):
                                self.assertEqual(tensor.data().tobytes(), contents,
                                                 f"episode {episode} retained stochastic tensor {index}")
                    runs.append(episodes)
                for episode, ((actual, actual_dynamics), (expected, expected_dynamics)) in enumerate(zip(*runs, strict=True)):
                    self.assert_episode_equal(actual, expected, actual_dynamics, expected_dynamics,
                                              f"stochastic episode {episode}")

    def test_real_rollouts_feed_production_learning_and_retain_public_outputs(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(811)
                captured_model, eager_model = ActorCritic(device), ActorCritic(device)
                for destination, source in zip(get_parameters(eager_model), get_parameters(captured_model), strict=True):
                    destination.assign(source.detach()).realize()
                options = dict(learning_rate=3e-4, gamma=0.93, entropy_coefficient=0.017, value_coefficient=0.7)
                captured, eager = Learner(captured_model, **options), Learner(eager_model, **options)
                retained = []
                # Actual collected tensors, not clones or synthetic substitutes,
                # cross into the production captured learner on every episode.
                # Stable underflow-separated decisions avoid stochastic branch
                # divergence from permissible learning roundoff; the separate
                # stochastic test above checks actual random-stream progression.
                for episode, (initial_action, later_action) in enumerate(((0, 1), (2, 3), (0, 1), (2, 3))):
                    with self.subTest(episode=episode):
                        for model in (captured_model, eager_model):
                            set_recurrent_transition_policy(model, device, initial_action, later_action)
                        batch = world(device, episode)
                        dynamics, reference = MazeDynamics(batch.mazes, device), MazeDynamics(batch.mazes, device)
                        supply_non_spawn_state(dynamics, episode)
                        supply_non_spawn_state(reference, episode)
                        before = [parameter.data().tobytes() for parameter in get_parameters(captured_model)]
                        actual = collect_rollout(batch, dynamics, captured, 6)
                        self.assertEqual([parameter.data().tobytes() for parameter in get_parameters(captured_model)], before)
                        expected = reference_episode(batch, reference, eager, 6)
                        self.assert_episode_equal(actual, expected, dynamics, reference, f"consumer episode {episode}")
                        outputs = public_tensors(actual, dynamics)
                        snapshots = [tensor.data().tobytes() for tensor in outputs]
                        with Context(TRAINING=1):
                            expected_metrics, _, expected_gradients = reference_learning_episode(
                                eager, expected.observations, expected.actions, expected.rewards)
                        metrics = captured.update(actual.observations, actual.actions, actual.rewards)
                        self.assert_tensor_close(metrics, expected_metrics, f"episode {episode} losses")
                        for index, (value, target) in enumerate(zip(captured._gradient_sums, expected_gradients, strict=True)):
                            self.assert_tensor_close(value, target, f"episode {episode} gradient {index}")
                        for index, (value, target) in enumerate(zip(captured.optimizer.params, eager.optimizer.params, strict=True)):
                            self.assert_tensor_close(value, target, f"episode {episode} parameter {index}", atol=2e-5)
                        actual_adam = (captured.optimizer.b1_t, captured.optimizer.b2_t,
                                       *captured.optimizer.m, *captured.optimizer.v)
                        expected_adam = (eager.optimizer.b1_t, eager.optimizer.b2_t, *eager.optimizer.m, *eager.optimizer.v)
                        for index, (value, target) in enumerate(zip(actual_adam, expected_adam, strict=True)):
                            self.assert_tensor_close(value, target, f"episode {episode} Adam {index}", atol=3e-7)
                        retained.append(((*outputs, metrics), [*snapshots, metrics.data().tobytes()]))
                        for saved_episode, (saved, contents) in enumerate(retained):
                            for index, (tensor, snapshot) in enumerate(zip(saved, contents, strict=True)):
                                self.assertEqual(tensor.data().tobytes(), snapshot,
                                                 f"episode {episode} retained consumer episode {saved_episode} tensor {index}")


if __name__ == "__main__":
    unittest.main()
