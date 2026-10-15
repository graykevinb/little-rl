import math
import unittest

from tinygrad import Context, Tensor, dtypes

from train.learner import ActorCritic, _stable_sigmoid


class LSTMNumericalStabilityTests(unittest.TestCase):
    def test_sigmoid_zero_and_saturation_have_the_correct_derivatives(self):
        with Context(DEV="CPU", JIT=0, BEAM=0):
            x = Tensor([-100.0, -2.0, 0.0, 2.0, 100.0], device="CPU")
            y = _stable_sigmoid(x)
            y.sum().backward()
            for value, actual, derivative in zip(x.tolist(), y.tolist(), x.grad.tolist()):
                expected = 1 / (1 + math.exp(-value))
                self.assertTrue(math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7))
                self.assertTrue(math.isclose(derivative, expected * (1 - expected), rel_tol=1e-6, abs_tol=1e-7))

    def test_recurrent_gradients_match_lstm_math_including_saturated_cell(self):
        cases = ((-0.7, 0.8, -0.3, 0.4, 3.0), (0.0, 5.0, -2.0, 0.0, -50.0))
        with Context(DEV="CPU", JIT=0, BEAM=0):
            for input_gate, forget_gate, candidate_gate, output_gate, initial_cell in cases:
                with self.subTest(initial_cell=initial_cell):
                    model = ActorCritic("CPU")
                    model.memory.weight.assign(Tensor.zeros_like(model.memory.weight)).realize()
                    gates = (input_gate, forget_gate, candidate_gate, output_gate)
                    model.memory.bias.assign(Tensor.cat(
                        *(Tensor.full((256,), value, device="CPU") for value in gates))).realize()
                    features = Tensor.zeros(2, 128, device="CPU")
                    hidden = Tensor.zeros(2, 256, device="CPU")
                    cell = Tensor.full((2, 256), initial_cell, device="CPU")
                    actions = Tensor.full((2,), -1, device="CPU", dtype=dtypes.int32)
                    rewards = Tensor.zeros(2, device="CPU")
                    _, _, state = model.recurrent(features, (hidden, cell), actions, rewards)
                    state[0].sum().backward()
                    sigmoid = lambda value: 1 / (1 + math.exp(-value))
                    i, f, o = sigmoid(input_gate), sigmoid(forget_gate), sigmoid(output_gate)
                    g = math.tanh(candidate_gate)
                    expected_cell = f * initial_cell + i * g
                    t = math.tanh(expected_cell)
                    dc = o * (1 - t * t)
                    expected = (dc * i * (1 - i) * g,
                                dc * f * (1 - f) * initial_cell,
                                dc * i * (1 - g * g), o * (1 - o) * t)
                    for row in state[0].tolist():
                        for value in row:
                            self.assertTrue(math.isclose(value, o * t, rel_tol=3e-5, abs_tol=3e-6))
                    for row in cell.grad.tolist():
                        for value in row:
                            self.assertTrue(math.isclose(value, dc * f, rel_tol=3e-5, abs_tol=3e-6))
                    gradient = model.memory.bias.grad.tolist()
                    for gate, value in enumerate(expected):
                        for actual in gradient[gate * 256:(gate + 1) * 256]:
                            self.assertTrue(math.isclose(actual, 2 * value, rel_tol=3e-5, abs_tol=3e-6))


if __name__ == "__main__":
    unittest.main()
