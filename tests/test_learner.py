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
    def test_discounted_returns_include_final_bootstrap_for_every_environment(self):
        for device in devices():
            with self.subTest(device=device):
                rewards = Tensor([[1.0, -1.0], [2.0, 3.0], [4.0, 0.0]], device=device)
                bootstrap = Tensor([8.0, 2.0], device=device)
                with forbid_readback():
                    targets = discounted_returns(rewards, bootstrap, 0.5)
                self.assertEqual(targets.tolist(), [[4.0, 0.75], [6.0, 3.5], [8.0, 1.0]])
                single_step = discounted_returns(rewards[:1], bootstrap, 0.5)
                self.assertEqual(single_step.tolist(), [[5.0, 0.0]])
                undiscounted = discounted_returns(rewards, bootstrap, 1.0)
                self.assertEqual(undiscounted.tolist(), [[15.0, 4.0], [14.0, 5.0], [12.0, 2.0]])

    def test_sampling_uses_policy_on_device_without_changing_parameters(self):
        for device in devices():
            with self.subTest(device=device):
                Tensor.manual_seed(7)
                model = ActorCritic(device)
                learner = Learner(model)
                model.policy.weight.assign(Tensor.zeros_like(model.policy.weight)).realize()
                model.policy.bias.assign(Tensor([-30.0, -30.0, 30.0, -30.0], device=device)).realize()
                observations = Tensor.ones(16, 1, 64, 64, device=device).realize()
                parameters = get_parameters(model)
                before = [parameter.data().tobytes() for parameter in parameters]
                with forbid_readback():
                    first = learner.sample(observations)
                    second = learner.sample(observations)
                self.assertEqual(first.device, Device.canonicalize(device))
                self.assertEqual(first.dtype, dtypes.int32)
                self.assertEqual(first.tolist(), [2] * 16)
                self.assertEqual(second.tolist(), [2] * 16)
                self.assertEqual([parameter.data().tobytes() for parameter in parameters], before)
                self.assertTrue(all(parameter.grad is None for parameter in parameters))
                model.policy.bias.assign(Tensor.zeros_like(model.policy.bias)).realize()
                with forbid_readback():
                    uniform_first = learner.sample(observations)
                    uniform_second = learner.sample(observations)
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
                probabilities_before = model(observation)[0].softmax().tolist()[0]
                policy_before = model.policy.weight.data().tobytes()
                with forbid_readback():
                    metrics = learner.update(rollout, actions, rewards, observation)
                expected_policy_loss = -math.log(4.0)
                total_loss, policy_loss, value_loss = metrics.tolist()
                self.assertAlmostEqual(policy_loss, expected_policy_loss, places=5)
                self.assertAlmostEqual(value_loss, 5.0, places=5)
                self.assertAlmostEqual(total_loss, expected_policy_loss + 2.5, places=5)
                logits_after, values_after = model(observation)
                probabilities_after = logits_after.softmax().tolist()[0]
                self.assertGreater(probabilities_after[0], probabilities_before[0])
                self.assertLess(probabilities_after[1], probabilities_before[1])
                # Mean target is -1. A non-detached policy advantage adds a
                # spurious critic gradient large enough to reverse this step.
                self.assertLess(values_after.tolist()[0], 0.0)
                self.assertNotEqual(model.policy.weight.data().tobytes(), policy_before)
                saved_metrics = metrics.data().tobytes()
                with forbid_readback():
                    learner.update(rollout, actions, rewards, observation)
                self.assertEqual(metrics.data().tobytes(), saved_metrics)


if __name__ == "__main__":
    unittest.main()
