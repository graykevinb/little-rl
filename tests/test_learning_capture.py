"""Behavioral equivalence of truncated A2C and shared-optimizer replay.

The controller runs these with the shared training lock and JITBEAM=2.
The 65-step case exercises real 64-step truncation plus an unequal tail;
these are regressions, not reduced-workload performance benchmarks.
Public metric cloning/realization remains tensor work outside replay.
"""

import math
import unittest

from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters

from train.learner import ActorCritic, Learner, discounted_returns


def devices():
    return ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def reference_chunk(learner, observations, actions, targets, previous_actions, previous_rewards, state):
    """Eager truncated A2C, independent of Learner's learning/capture methods."""
    learner.optimizer.zero_grad()
    length, batch = actions.shape
    state = tuple(tensor.detach() for tensor in state)
    features = learner.model.encode(observations.reshape(length * batch, 1, 64, 64)).reshape(length, batch, 128)
    policies, critics = [], []
    for step in range(length):
        policy, critic, state = learner.model.recurrent(features[step], state,
                                                      previous_actions[step], previous_rewards[step])
        policies.append(policy)
        critics.append(critic)
    logp = Tensor.stack(*policies).log_softmax()
    values = Tensor.stack(*critics)
    policy_loss = -(logp.gather(2, actions.unsqueeze(-1)).squeeze(-1) * (targets - values).detach()).mean()
    value_loss = (values - targets).square().mean()
    entropy = -(logp.exp() * logp).sum(-1).mean()
    loss = policy_loss + learner.value_coefficient * value_loss - learner.entropy_coefficient * entropy
    loss.backward()
    metrics = Tensor.stack(loss, policy_loss, value_loss).detach().clone().realize()
    state = tuple(tensor.detach().clone().realize() for tensor in state)
    gradients = [parameter.grad.detach().clone().realize() for parameter in learner.optimizer.params]
    learner.optimizer.zero_grad()
    return metrics, state, gradients


def reference_episode(learner, observations, actions, rewards):
    length, batch = rewards.shape
    device = learner.model.device
    targets = discounted_returns(rewards, learner.gamma)
    previous_actions = Tensor.cat(Tensor.full((1, batch), -1, device=device, dtype=dtypes.int32),
                                  actions[:-1], dim=0).realize()
    previous_rewards = Tensor.cat(Tensor.zeros(1, batch, device=device), rewards[:-1], dim=0).realize()
    state = learner.model.initial_state(batch)
    metrics = Tensor.zeros(3, device=device)
    sums = [Tensor.zeros_like(parameter) for parameter in learner.optimizer.params]
    boundaries = []
    for start in range(0, length, 64):
        end = min(start + 64, length)
        inputs = [tensor[start:end] for tensor in (observations, actions, targets, previous_actions, previous_rewards)]
        chunk_metrics, state, gradients = reference_chunk(learner, *inputs, state)
        boundaries.append(state)
        weight = (end - start) / length
        metrics = (metrics + chunk_metrics * weight).realize()
        sums = [(total + gradient * weight).realize() for total, gradient in zip(sums, gradients)]
    for parameter, total in zip(learner.optimizer.params, sums):
        parameter.grad = total
    learner.optimizer.step()
    learner.optimizer.zero_grad()
    return metrics, boundaries, sums


class BoundaryProbe(Learner):
    """Keep device snapshots of actual chunk states, including capture outputs."""
    def _update_episode(self, *args):
        self.boundaries = []
        return super()._update_episode(*args)

    def _chunk_gradients(self, *args):
        metrics, state, gradients = super()._chunk_gradients(*args)
        # These copies execute inside capture. On replay their buffers are
        # reused, just like the production metrics buffer.
        self.boundaries.append(tuple(tensor.clone().realize() for tensor in state))
        return metrics, state, gradients


class LearningCaptureTests(unittest.TestCase):
    def assert_tensor_close(self, actual, expected, label, atol=3e-6):
        self.assertEqual(actual.shape, expected.shape, label)
        self.assertEqual(actual.dtype, expected.dtype, label)
        actual_values = actual.flatten().tolist()
        expected_values = expected.flatten().tolist()
        self.assertEqual(len(actual_values), len(expected_values), f"{label} element count")
        for index, (actual_value, expected_value) in enumerate(zip(actual_values, expected_values, strict=True)):
            self.assertTrue(math.isfinite(actual_value), f"{label} element {index}: nonfinite actual {actual_value}")
            self.assertTrue(math.isfinite(expected_value), f"{label} element {index}: nonfinite expected {expected_value}")
            self.assertLessEqual(abs(actual_value - expected_value), atol + 3e-4 * abs(expected_value),
                                 f"{label} element {index}: actual={actual_value}, expected={expected_value}, "
                                 f"atol={atol}, rtol=3e-4")

    def assert_zero_predecessor_contribution(self, predecessor, label):
        # tinygrad may materialize a zero gradient for a disconnected leaf.
        # Either representation is valid, but any nonzero or nonfinite value
        # is numerical leakage across the truncation boundary.
        gradient = predecessor.grad
        if gradient is None:
            return
        self.assertEqual(gradient.shape, predecessor.shape, label)
        values = gradient.flatten().tolist()
        self.assertEqual(len(values), predecessor.numel(), f"{label} element count")
        for index, value in enumerate(values):
            self.assertTrue(math.isfinite(value), f"{label} element {index}: nonfinite {value}")
            self.assertEqual(value, 0.0, f"{label} element {index}: predecessor contribution {value}")

    def assert_learning_result(self, captured, eager, metrics, expected_metrics, expected_gradients, label):
        self.assert_tensor_close(metrics, expected_metrics, f"{label} losses")
        for index, (actual, expected) in enumerate(zip(captured._gradient_sums, expected_gradients, strict=True)):
            self.assert_tensor_close(actual, expected, f"{label} gradient {index}")
        for index, (actual, expected) in enumerate(zip(captured.optimizer.params, eager.optimizer.params, strict=True)):
            self.assert_tensor_close(actual, expected, f"{label} parameter {index}", atol=2e-5)
        actual_adam = [captured.optimizer.b1_t, captured.optimizer.b2_t,
                       *captured.optimizer.m, *captured.optimizer.v]
        expected_adam = [eager.optimizer.b1_t, eager.optimizer.b2_t, *eager.optimizer.m, *eager.optimizer.v]
        for index, (actual, expected) in enumerate(zip(actual_adam, expected_adam, strict=True)):
            self.assert_tensor_close(actual, expected, f"{label} Adam {index}", atol=3e-7)

    def test_consecutive_episode_replays_match_eager_truncated_a2c_and_adam(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=1, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(401)
                captured_model, eager_model = ActorCritic(device), ActorCritic(device)
                for destination, source in zip(get_parameters(eager_model), get_parameters(captured_model), strict=True):
                    destination.assign(source.detach()).realize()
                options = dict(learning_rate=3e-4, gamma=0.93, entropy_coefficient=0.017, value_coefficient=0.7)
                captured = BoundaryProbe(captured_model, **options)
                eager = Learner(eager_model, **options)
                retained = []
                # Warmup, capture, then two consecutive replays, with different
                # observations, actions and rewards on every update.
                for episode in range(4):
                    observations = (Tensor.rand(65, 1, 1, 64, 64, device=device) * (0.4 + episode * 0.1)
                                    + episode * 0.03).realize()
                    actions = Tensor([[(step + episode) % 4] for step in range(65)],
                                     device=device, dtype=dtypes.int32).realize()
                    rewards = Tensor([[(0.23 if (step + episode) % 5 == 0 else -0.07)
                                       * (episode + 1)] for step in range(65)], device=device).realize()
                    expected_metrics, expected_boundaries, expected_gradients = reference_episode(
                        eager, observations, actions, rewards)
                    metrics = captured.update(observations, actions, rewards)
                    self.assert_learning_result(captured, eager, metrics, expected_metrics, expected_gradients,
                                                f"episode {episode}")
                    self.assertEqual(len(captured.boundaries), len(expected_boundaries))
                    for chunk, (actual, expected) in enumerate(zip(captured.boundaries, expected_boundaries, strict=True)):
                        for name, value, reference in zip(("hidden", "cell"), actual, expected, strict=True):
                            self.assertEqual(value.dtype, dtypes.float32)
                            self.assert_tensor_close(value, reference, f"episode {episode} chunk {chunk} {name}")
                    # Retain actual public outputs, not just immediate host
                    # copies: later resets/replays must not overwrite them.
                    retained.append((metrics, metrics.data().tobytes()))
                    for saved, snapshot in retained:
                        self.assertEqual(saved.data().tobytes(), snapshot)

    def test_uninstrumented_alternating_workspaces_share_current_parameters_and_adam(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=1, TRACEMETA=0, JIT=2):
                Tensor.manual_seed(419)
                captured_model, eager_model = ActorCritic(device), ActorCritic(device)
                for destination, source in zip(get_parameters(eager_model), get_parameters(captured_model), strict=True):
                    destination.assign(source.detach()).realize()
                options = dict(learning_rate=3e-4, gamma=0.91, entropy_coefficient=0.013, value_coefficient=0.6)
                # The actual candidate is the production class: no overrides,
                # monkeypatches or extra captured state-retention operations.
                captured = Learner(captured_model, **options)
                eager = Learner(eager_model, **options)
                retained = []
                # Warm both keys, capture both, then alternate two replays per
                # key. Each intervening update changes the shared model/Adam
                # buffers; neither workspace may retain stale weights/moments.
                keys = ((65, 1), (7, 2))
                for round_index in range(4):
                    for key_index, (length, batch) in enumerate(keys):
                        update_index = 2 * round_index + key_index
                        with self.subTest(update=update_index, length=length, batch=batch):
                            offsets = Tensor([0.13 * environment for environment in range(batch)],
                                             device=device).reshape(1, batch, 1, 1, 1)
                            observations = (Tensor.rand(length, batch, 1, 64, 64, device=device)
                                            * (0.35 + update_index * 0.04) + offsets
                                            + update_index * 0.02).realize()
                            actions = Tensor([[(step * (environment + 1) + update_index + environment) % 4
                                               for environment in range(batch)] for step in range(length)],
                                             device=device, dtype=dtypes.int32).realize()
                            # Distinct visual, action and reward histories per
                            # environment make broadcast/reset mistakes visible.
                            rewards = Tensor([[(0.17 if (step + environment + update_index) % 3 == 0 else -0.04)
                                               * (update_index + 1) * (1.0 if environment == 0 else -1.7)
                                               for environment in range(batch)] for step in range(length)],
                                             device=device).realize()
                            expected_metrics, _, expected_gradients = reference_episode(
                                eager, observations, actions, rewards)
                            metrics = captured.update(observations, actions, rewards)
                            self.assert_learning_result(captured, eager, metrics, expected_metrics, expected_gradients,
                                                        f"interleaved update {update_index} key {(length, batch)}")
                            retained.append((metrics, metrics.data().tobytes()))
                            # Includes metrics from the other key, warmup,
                            # capture and every preceding replay.
                            for saved, snapshot in retained:
                                self.assertEqual(saved.data().tobytes(), snapshot)

    def test_chunk_input_state_cannot_backpropagate_into_previous_chunk(self):
        for device in devices():
            with self.subTest(device=device), Context(DEV=device, TRAINING=1, TRACEMETA=0):
                Tensor.manual_seed(409)
                learner = Learner(ActorCritic(device), gamma=0.9)
                # An explicit differentiable predecessor distinguishes truncation
                # from simply passing numerically identical boundary values.
                predecessor = Tensor.full((1, 256), 0.2, device=device).clone().realize().is_param_(True)
                state = (predecessor.tanh(), predecessor * 0.7)
                observations = Tensor.full((1, 1, 1, 64, 64), 0.3, device=device)
                actions = Tensor([[2]], device=device, dtype=dtypes.int32)
                targets = Tensor([[1.3]], device=device)
                previous_actions = Tensor([[1]], device=device, dtype=dtypes.int32)
                previous_rewards = Tensor([[-0.2]], device=device)
                # Establish sensitivity: the same tail without detachment does
                # reach the predecessor. This is not a vacuous no-gradient check.
                _, values, _ = learner.model(observations[0], state, previous_actions[0], previous_rewards[0])
                values.sum().backward()
                predecessor_gradients = predecessor.grad.flatten().tolist()
                for index, value in enumerate(predecessor_gradients):
                    self.assertTrue(math.isfinite(value), f"predecessor gradient element {index}: nonfinite {value}")
                self.assertGreater(max(abs(value) for value in predecessor_gradients), 1e-7,
                                   "tail must be sensitive to the differentiable predecessor")
                predecessor.grad = None
                learner.optimizer.zero_grad()
                expected_metrics, expected_state, expected_gradients = reference_chunk(
                    learner, observations, actions, targets, previous_actions, previous_rewards, state)
                self.assert_zero_predecessor_contribution(predecessor, "reference truncated backward")
                # Start a separate accumulation window for the candidate. The
                # reference contribution was checked before this clear.
                predecessor.grad = None
                actual_metrics, actual_state, actual_gradients = learner._chunk_gradients(
                    observations, actions, targets, previous_actions, previous_rewards, state)
                self.assert_zero_predecessor_contribution(predecessor, "candidate truncated backward")
                self.assert_tensor_close(actual_metrics, expected_metrics, "detached boundary losses")
                for actual, expected in zip(actual_state, expected_state, strict=True):
                    self.assert_tensor_close(actual, expected, "detached boundary state")
                for index, (actual, expected) in enumerate(zip(actual_gradients, expected_gradients, strict=True)):
                    self.assert_tensor_close(actual, expected, f"detached boundary gradient {index}")


if __name__ == "__main__":
    unittest.main()
