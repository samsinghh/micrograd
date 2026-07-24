import math
import unittest

from micrograd.engine import Value


class ValueActivationTests(unittest.TestCase):
  def test_relu_gradient(self):
    positive = Value(2.0)
    negative = Value(-2.0)

    (positive.relu() + negative.relu()).backward()

    self.assertEqual(positive.grad, 1.0)
    self.assertEqual(negative.grad, 0.0)

  def test_sigmoid_gradient(self):
    value = Value(0.5)
    output = value.sigmoid()

    output.backward()

    self.assertAlmostEqual(value.grad, output.data * (1 - output.data))

  def test_sigmoid_is_stable_for_large_inputs(self):
    self.assertEqual(Value(1_000).sigmoid().data, 1.0)
    self.assertTrue(math.isclose(Value(-1_000).sigmoid().data, 0.0, abs_tol=1e-12))


if __name__ == '__main__':
  unittest.main()
