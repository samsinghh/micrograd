import random
from .engine import Value


class Module:
  def zero_grad(self):
    for parameter in self.parameters():
      parameter.grad = 0.0

  def parameters(self):
    return []


class Neuron(Module):
  def __init__(self, nin, activation='tanh'):
    if activation not in ('linear', 'relu', 'sigmoid', 'tanh'):
      raise ValueError(f"unsupported activation: {activation}")
    self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
    self.b = Value(random.uniform(-1, 1))
    self.activation = activation

  def __call__(self, x):
    act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
    return act if self.activation == 'linear' else getattr(act, self.activation)()
  
  def parameters(self):
    return self.w + [self.b]

class Layer(Module):
  def __init__(self, nin, nout, activation='tanh'):
    self.neurons = [Neuron(nin, activation) for _ in range(nout)]

  def __call__(self, x):
    outs = [n(x) for n in self.neurons]
    return outs[0] if len(outs) == 1 else outs
  
  def parameters(self):
    return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP(Module):
  def __init__(self, nin, nouts, activations=None):
    if activations is None:
      activations = ['tanh'] * len(nouts)
    elif isinstance(activations, str):
      activations = [activations] * len(nouts)
    elif len(activations) != len(nouts):
      raise ValueError('activations must have one entry per layer')

    sz = [nin] + nouts
    self.layers = [
      Layer(sz[i], sz[i+1], activations[i]) for i in range(len(nouts))
    ]

  def __call__(self, x):
    for layer in self.layers:
      x = layer(x)
    return x
  
  def parameters(self):
    return [p for layer in self.layers for p in layer.parameters()]
