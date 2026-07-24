# micrograd, extended

A small scalar-valued autograd engine and neural network library based on
Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd). I rebuilt
the core engine while following the project, then added a few experiments of
my own:

- configurable `tanh`, ReLU, sigmoid, and linear activations
- numerically stable sigmoid evaluation
- a shared `Module.zero_grad()` interface
- an SGD optimizer with optional momentum
- a deterministic XOR training demo and unit tests

The project intentionally stays small: every operation stores its local
backward function, and `Value.backward()` topologically walks the resulting
computation graph.

## Run it

From the directory containing this repository:

```bash
python3 -m micrograd.demo
python3 -m unittest discover -s micrograd/tests
```

## Example

```python
from micrograd.nn import MLP
from micrograd.optim import SGD

model = MLP(2, [4, 1], activations=['relu', 'sigmoid'])
optimizer = SGD(model.parameters(), learning_rate=0.05, momentum=0.9)

prediction = model([1.0, -1.0])
loss = (prediction - 1.0) ** 2

optimizer.zero_grad()
loss.backward()
optimizer.step()
```
