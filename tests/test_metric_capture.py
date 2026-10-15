"""Public metric values/ownership through changing-input metric replay.

Controller execution uses the shared training lock and JIT=2/JITBEAM=2.
These small workloads are semantic regressions, not performance evidence.
"""

import math
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tinygrad import Context, Device, Tensor, dtypes

from sim.dynamics import MazeDynamics
from sim.environments import MazeEnvironments
from train.learner import ActorCritic, Learner, discounted_returns
from train.main import HeadlessTrainer, TrainingConfig
from train.rollout import collect_rollout


def devices():
    return ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def forbid_readback():
    stack = ExitStack()
    for method in ("item", "data", "numpy", "tolist"):
        stack.enter_context(patch.object(Tensor, method, side_effect=AssertionError("Metric-path host readback")))
    return stack


def eager_losses(learner, observations, actions, rewards):
    """Forward-only eager loss oracle; does not call candidate metric methods."""
    length, size = rewards.shape
    device = learner.model.device
    with Context(DEV=device, TRAINING=1, TRACEMETA=0):
        targets = discounted_returns(rewards, learner.gamma)
        previous_actions = Tensor.cat(Tensor.full((1, size), -1, device=device, dtype=dtypes.int32),
                                      actions[:-1], dim=0).realize()
        previous_rewards = Tensor.cat(Tensor.zeros(1, size, device=device), rewards[:-1], dim=0).realize()
        state = learner.model.initial_state(size)
        metrics = Tensor.zeros(3, device=device).realize()
        for start in range(0, length, 64):
            end = min(start + 64, length)
            features = learner.model.encode(observations[start:end].reshape(
                (end - start) * size, 1, 64, 64)).reshape(end - start, size, 128)
            policies, values = [], []
            for offset in range(end - start):
                step = start + offset
                policy, value, state = learner.model.recurrent(
                    features[offset], state, previous_actions[step], previous_rewards[step])
                policies.append(policy)
                values.append(value)
            logp = Tensor.stack(*policies).log_softmax()
            critic = Tensor.stack(*values)
            selected = logp.gather(2, actions[start:end].unsqueeze(-1)).squeeze(-1)
            policy_loss = -(selected * (targets[start:end] - critic).detach()).mean()
            value_loss = (critic - targets[start:end]).square().mean()
            entropy = -(logp.exp() * logp).sum(-1).mean()
            loss = policy_loss + learner.value_coefficient * value_loss - learner.entropy_coefficient * entropy
            metrics = (metrics + Tensor.stack(loss, policy_loss, value_loss).detach()
                       * ((end - start) / length)).realize()
            Tensor.realize(*state)
            state = tuple(tensor.detach() for tensor in state)
        return metrics


def provider(config, device):
    return MazeEnvironments(seed=config.seed, grid_width=config.grid_width, grid_height=config.grid_height,
                            width=64, height=64, device=device, precision=config.simulator_precision)


class MetricCaptureTests(unittest.TestCase):
    def assert_metrics(self, actual, expected, size, device, label):
        self.assertEqual(actual.shape, (size,), label)
        self.assertEqual(actual.dtype, dtypes.float32, label)
        self.assertEqual(actual.device, Device.canonicalize(device), label)
        actual_values, expected_values = actual.tolist(), expected.tolist()
        self.assertEqual(len(actual_values), len(expected_values), label)
        for index, (value, reference) in enumerate(zip(actual_values, expected_values, strict=True)):
            self.assertTrue(math.isfinite(value), f"{label} metric {index}: {value}")
            self.assertTrue(math.isfinite(reference), f"{label} reference {index}: {reference}")
            self.assertLessEqual(abs(value - reference), 3e-6 + 3e-4 * abs(reference),
                                 f"{label} metric {index}: actual={value}, expected={reference}")

    def assert_retained(self, retained, label):
        for index, (tensor, snapshot) in enumerate(retained):
            self.assertEqual(tensor.data().tobytes(), snapshot, f"{label} retained output {index}")

    def test_public_loss_snapshots_match_eager_across_interleaved_learning_replays(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=1, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(811)
                learner = Learner(ActorCritic(device), gamma=0.93, entropy_coefficient=0.017, value_coefficient=0.7)
                retained = []
                # Warm both workloads, capture both, then interleave two
                # changing-input replays per workload on shared weights/Adam.
                for round_index in range(4):
                    for key_index, (length, size) in enumerate(((2, 1), (3, 2))):
                        update = 2 * round_index + key_index
                        with self.subTest(update=update, workload=(length, size)):
                            observations = (Tensor.rand(length, size, 1, 64, 64, device=device)
                                            * (0.3 + 0.04 * update) + 0.02 * update).realize()
                            actions = Tensor([[(step + environment + update) % 4 for environment in range(size)]
                                              for step in range(length)], device=device, dtype=dtypes.int32).realize()
                            rewards = Tensor([[(0.19 if (step + environment + update) % 3 == 0 else -0.07)
                                               * (update + 1) * (1 if environment == 0 else -0.8)
                                               for environment in range(size)] for step in range(length)],
                                             device=device).realize()
                            expected = eager_losses(learner, observations, actions, rewards)
                            with forbid_readback():
                                actual = learner.update(observations, actions, rewards)
                            self.assert_metrics(actual, expected, 3, device, f"learner update {update}")
                            retained.append((actual, actual.data().tobytes()))
                            self.assert_retained(retained, f"learner update {update}")

    def test_production_training_metrics_match_eager_reductions_and_retain_both_workloads(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                configs = (TrainingConfig(seed=823, grid_width=2, grid_height=2, batch_size=1,
                                          episode_length=2, gamma=0.93, device=device),
                           TrainingConfig(seed=827, grid_width=3, grid_height=2, batch_size=2,
                                          episode_length=3, gamma=0.93, device=device))
                trainer = HeadlessTrainer(configs[0])
                environments = (trainer.environments, provider(configs[1], device))
                references = tuple(provider(config, device) for config in configs)
                retained = []
                for round_index in range(4):
                    for key_index, config in enumerate(configs):
                        update = 2 * round_index + key_index
                        with self.subTest(update=update, workload=(config.episode_length, config.batch_size)):
                            # Exercise the real unmodified trainer/learner, not
                            # overrides or mocked metric inputs. Public config
                            # and providers select alternating structural worlds.
                            trainer.config, trainer.environments = config, environments[key_index]
                            # Saturated real sampling makes reference/production
                            # actions identical despite their separate RNG draws.
                            # Alternate forward/backward to vary reward, collision
                            # and exploration reductions on fresh maze streams.
                            action = (round_index + key_index) % 2
                            trainer.model.policy.weight.assign(Tensor.zeros_like(trainer.model.policy.weight)).realize()
                            trainer.model.policy.bias.assign(Tensor(
                                [1000.0 if index == action else -1000.0 for index in range(4)], device=device)).realize()
                            batch = references[key_index].next_batch(config.batch_size)
                            dynamics = MazeDynamics(batch.mazes, device)
                            rollout = collect_rollout(batch, dynamics, trainer.learner, config.episode_length)
                            losses = eager_losses(trainer.learner, rollout.observations, rollout.actions, rollout.rewards)
                            episode_return = rollout.rewards.sum(axis=0).mean()
                            collisions = rollout.collisions.float().mean()
                            coverage = dynamics.visited.float().mean()
                            expected = Tensor.cat(losses, Tensor.stack(episode_return, collisions, coverage)).detach().realize()
                            with forbid_readback():
                                actual = trainer.train_batch()
                            self.assert_metrics(actual, expected, 6, device, f"training update {update}")
                            retained.append((actual, actual.data().tobytes()))
                            self.assert_retained(retained, f"training update {update}")


if __name__ == "__main__":
    unittest.main()
