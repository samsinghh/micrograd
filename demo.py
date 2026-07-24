import random

from .nn import MLP


def main():
  random.seed(1337)

  xs = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
  ys = [1.0, -1.0, -1.0, 1.0]
  model = MLP(2, [4, 4, 1])
  epochs = 1_000

  print("Predictions before training:")
  print_predictions(model, xs)

  for epoch in range(epochs):
    predictions = [model(x) for x in xs]
    loss = sum((prediction - target) ** 2 for prediction, target in zip(predictions, ys))

    for parameter in model.parameters():
      parameter.grad = 0.0
    loss.backward()

    learning_rate = 0.1
    for parameter in model.parameters():
      parameter.data -= learning_rate * parameter.grad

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
