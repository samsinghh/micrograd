import random

from .nn import MLP
from .optim import SGD


def main():
  random.seed(1337)

  xs = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
  ys = [1.0, -1.0, -1.0, 1.0]
  model = MLP(2, [4, 4, 1], activations=['relu', 'relu', 'tanh'])
  optimizer = SGD(model.parameters(), learning_rate=0.05, momentum=0.9)
  epochs = 1_000

  print("Predictions before training:")
  print_predictions(model, xs)

  for epoch in range(epochs):
    predictions = [model(x) for x in xs]
    loss = sum((prediction - target) ** 2 for prediction, target in zip(predictions, ys))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0 or epoch == epochs - 1:
      print(f"epoch {epoch:4d} | loss {loss.data:.4f}")

  print("\nPredictions after training:")
  print_predictions(model, xs)


def print_predictions(model, xs):
  for x in xs:
    prediction = model(x).data
    print(f"{x} -> {prediction:+.3f}")


if __name__ == "__main__":
  main()
