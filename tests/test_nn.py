import unittest

from micrograd.engine import Value
from micrograd.nn import MLP
from micrograd.optim import SGD


class NetworkTests(unittest.TestCase):
  def test_mlp_supports_per_layer_activations(self):
    model = MLP(2, [3, 1], activations=['relu', 'sigmoid'])

    output = model([1.0, -1.0])

    self.assertIsInstance(output, Value)
    self.assertGreaterEqual(output.data, 0.0)
    self.assertLessEqual(output.data, 1.0)

  def test_mlp_rejects_wrong_number_of_activations(self):
    with self.assertRaises(ValueError):
      MLP(2, [3, 1], activations=['relu'])

  def test_sgd_updates_parameters_and_clears_gradients(self):
    parameter = Value(2.0)
    optimizer = SGD([parameter], learning_rate=0.1, momentum=0.9)
    parameter.grad = 3.0

    optimizer.step()
    self.assertAlmostEqual(parameter.data, 1.7)

    optimizer.zero_grad()
    self.assertEqual(parameter.grad, 0.0)


if __name__ == '__main__':
  unittest.main()
