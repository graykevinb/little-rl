import math
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tinygrad import Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters

from train.learner import ActorCritic, Learner, discounted_returns


def devices():
    return ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def forbid_readback():
    stack = ExitStack()
    for method in ("item", "data", "numpy", "tolist"):
        stack.enter_context(patch.object(Tensor, method, side_effect=AssertionError("Host readback during learning")))
    return stack


class LearnerTests(unittest.TestCase):
    def test_discounted_returns_stop_at_terminal_episode_boundary(self):
        for device in devices():
            with self.subTest(device=device):
                rewards = Tensor([[1.0, -1.0], [2.0, 3.0], [4.0, 0.0]], device=device)
                with forbid_readback():
                    targets = discounted_returns(rewards, 0.5)
                self.assertEqual(targets.tolist(), [[3.0, 0.5], [4.0, 3.0], [4.0, 0.0]])
                single_step = discounted_returns(rewards[:1], 0.5)
                self.assertEqual(single_step.tolist(), [[1.0, -1.0]])
                undiscounted = discounted_returns(rewards, 1.0)
                self.assertEqual(undiscounted.tolist(), [[7.0, 2.0], [6.0, 3.0], [4.0, 0.0]])

    def test_sampling_uses_policy_on_device_without_changing_parameters(self):
        for device in devices():
            with self.subTest(device=device):
                Tensor.manual_seed(7)
                model = ActorCritic(device)
                learner = Learner(model)
                model.policy.weight.assign(Tensor.zeros_like(model.policy.weight)).realize()
                model.policy.bias.assign(Tensor([-30.0, -30.0, 30.0, -30.0], device=device)).realize()
                observations = Tensor.ones(16, 1, 64, 64, device=device).realize()
                state = model.initial_state(16)
                previous_actions = Tensor.full((16,), -1, device=device, dtype=dtypes.int32)
                previous_rewards = Tensor.zeros(16, device=device)
                parameters = get_parameters(model)
                before = [parameter.data().tobytes() for parameter in parameters]
                with forbid_readback():
                    first, state = learner.sample(observations, state, previous_actions, previous_rewards)
                    second, state = learner.sample(observations, state, first, previous_rewards)
                self.assertEqual(first.device, Device.canonicalize(device))
                self.assertEqual(first.dtype, dtypes.int32)
                self.assertEqual(first.tolist(), [2] * 16)
                self.assertEqual(second.tolist(), [2] * 16)
                self.assertEqual([parameter.data().tobytes() for parameter in parameters], before)
                self.assertTrue(all(parameter.grad is None for parameter in parameters))
                model.policy.bias.assign(Tensor.zeros_like(model.policy.bias)).realize()
                with forbid_readback():
                    uniform_first, state = learner.sample(observations, state, second, previous_rewards)
                    uniform_second, state = learner.sample(observations, state, uniform_first, previous_rewards)
                first_draw, second_draw = uniform_first.tolist(), uniform_second.tolist()
                self.assertTrue(all(0 <= action < 4 for action in first_draw + second_draw))
                self.assertNotEqual(first_draw, second_draw)

    def test_full_rollout_updates_actor_and_critic_in_reward_direction(self):
        for device in devices():
            with self.subTest(device=device):
                Tensor.manual_seed(11)
                model = ActorCritic(device)
                for head in (model.policy, model.value):
                    head.weight.assign(Tensor.zeros_like(head.weight)).realize()
                    head.bias.assign(Tensor.zeros_like(head.bias)).realize()
                learner = Learner(model, learning_rate=1e-3, gamma=0.0, entropy_coefficient=0.0)
                observation = Tensor.ones(1, 1, 64, 64, device=device).realize()
                rollout = observation.unsqueeze(0).expand(2, 1, 1, 64, 64).contiguous().realize()
                actions = Tensor([[0], [1]], device=device, dtype=dtypes.int32)
                rewards = Tensor([[1.0], [-3.0]], device=device)
                state = model.initial_state(1)
                previous_actions = Tensor.full((1,), -1, device=device, dtype=dtypes.int32)
                previous_rewards = Tensor.zeros(1, device=device)
                probabilities_before = model(observation, state, previous_actions, previous_rewards)[0].softmax().tolist()[0]
                policy_before = model.policy.weight.data().tobytes()
                with forbid_readback():
                    metrics = learner.update(rollout, actions, rewards)
                expected_policy_loss = -math.log(4.0)
                total_loss, policy_loss, value_loss = metrics.tolist()
                self.assertAlmostEqual(policy_loss, expected_policy_loss, places=5)
                self.assertAlmostEqual(value_loss, 5.0, places=5)
                self.assertAlmostEqual(total_loss, expected_policy_loss + 2.5, places=5)
                logits_after, values_after, _ = model(observation, state, previous_actions, previous_rewards)
                probabilities_after = logits_after.softmax().tolist()[0]
                self.assertGreater(probabilities_after[0], probabilities_before[0])
                self.assertLess(probabilities_after[1], probabilities_before[1])
                # Mean target is -1. A non-detached policy advantage adds a
                # spurious critic gradient large enough to reverse this step.
                self.assertLess(values_after.tolist()[0], 0.0)
                self.assertNotEqual(model.policy.weight.data().tobytes(), policy_before)
                saved_metrics = metrics.data().tobytes()
                with forbid_readback():
                    learner.update(rollout, actions, rewards)
                self.assertEqual(metrics.data().tobytes(), saved_metrics)

    def test_image_history_changes_decisions_and_reset_removes_history(self):
        for device in devices():
            with self.subTest(device=device):
                Tensor.manual_seed(21)
                model = ActorCritic(device)
                previous_actions = Tensor.full((2,), -1, device=device, dtype=dtypes.int32)
                previous_rewards = Tensor.zeros(2, device=device)
                # Different visual histories, followed by the exact same current image.
                history = Tensor.cat(Tensor.zeros(1, 1, 64, 64, device=device),
                                     Tensor.ones(1, 1, 64, 64, device=device), dim=0)
                current = Tensor.ones(2, 1, 64, 64, device=device) * 0.5
                with forbid_readback():
                    _, _, memory = model(history, model.initial_state(2), previous_actions, previous_rewards)
                    logits, _, _ = model(current, memory, previous_actions, previous_rewards)
                    reset_logits, _, _ = model(current, model.initial_state(2), previous_actions, previous_rewards)
                    _, _, single_memory = model(history[:1], model.initial_state(1),
                                                previous_actions[:1], previous_rewards[:1])
                    single_logits, _, _ = model(current[:1], single_memory,
                                               previous_actions[:1], previous_rewards[:1])
                remembered = logits.tolist()
                self.assertGreater(max(abs(a - b) for a, b in zip(*remembered)), 1e-6)
                self.assertEqual(reset_logits.tolist()[0], reset_logits.tolist()[1])
                for actual, expected in zip(remembered[0], single_logits.tolist()[0]):
                    self.assertAlmostEqual(actual, expected, places=5)

    def test_chunk_boundary_matches_serial_policy_and_trains_encoder_and_memory(self):
        for device in devices():
            with self.subTest(device=device):
                Tensor.manual_seed(31)
                model = ActorCritic(device)
                learner = Learner(model)
                observations = Tensor.rand(65, 1, 1, 64, 64, device=device).realize()
                actions = Tensor([[step % 4] for step in range(65)], device=device, dtype=dtypes.int32)
                rewards = Tensor([[0.1 if step % 3 == 0 else -0.03] for step in range(65)], device=device)
                state = model.initial_state(1)
                previous_actions = Tensor.full((1,), -1, device=device, dtype=dtypes.int32)
                previous_rewards = Tensor.zeros(1, device=device)
                logits, values = [], []
                for step in range(65):
                    policy, value, state = model(observations[step], state, previous_actions, previous_rewards)
                    Tensor.realize(policy, value, *state)
                    state = tuple(tensor.detach() for tensor in state)
                    logits.append(policy)
                    values.append(value)
                    previous_actions, previous_rewards = actions[step], rewards[step]
                logp = Tensor.stack(*logits).log_softmax()
                values = Tensor.stack(*values)
                targets = discounted_returns(rewards, learner.gamma)
                expected_policy = -(logp.gather(2, actions.unsqueeze(-1)).squeeze(-1)
                                    * (targets - values)).mean().item()
                expected_value = (values - targets).square().mean().item()
                before = [parameter.data().tobytes() for parameter in
                          (model.conv1.weight, model.hidden.weight, model.memory.weight)]
                with forbid_readback():
                    metrics = learner.update(observations, actions, rewards)
                self.assertAlmostEqual(metrics.tolist()[1], expected_policy, places=5)
                self.assertAlmostEqual(metrics.tolist()[2], expected_value, places=5)
                for parameter, old in zip((model.conv1.weight, model.hidden.weight, model.memory.weight), before):
                    self.assertNotEqual(parameter.data().tobytes(), old)


if __name__ == "__main__":
    unittest.main()
