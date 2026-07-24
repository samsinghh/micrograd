class SGD:
  """Stochastic gradient descent with optional momentum."""

  def __init__(self, parameters, learning_rate=0.01, momentum=0.0):
    if learning_rate <= 0:
      raise ValueError('learning_rate must be positive')
    if not 0 <= momentum < 1:
      raise ValueError('momentum must be in [0, 1)')

    self.parameters = list(parameters)
    self.learning_rate = learning_rate
    self.momentum = momentum
    self._velocity = [0.0] * len(self.parameters)

  def zero_grad(self):
    for parameter in self.parameters:
      parameter.grad = 0.0

  def step(self):
    for index, parameter in enumerate(self.parameters):
      velocity = self.momentum * self._velocity[index] + parameter.grad
      self._velocity[index] = velocity
      parameter.data -= self.learning_rate * velocity
