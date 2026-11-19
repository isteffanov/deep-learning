from functools import partial

import numpy as np

from dl_lib.perceptron.xor import Xor
from dl_lib.perceptron.datasets import xor_dataset
from dl_lib.perceptron.functional import numerical_gradient, gradient_descent_step
from dl_lib.losses.functional import binary_cross_entropy
from dl_lib.activations.functional import sigmoid

def main() -> int:

    attempt(1, 0)
    attempt(2, 1)

    return 0

def attempt(n, seed):
    model = Xor(seed=seed, activation=sigmoid)
    dataset = xor_dataset()

    history = train(
        model,
        dataset,
        learning_rate=0.1,
        num_epochs=100_000,
        log_every=20_000,
        loss=binary_cross_entropy)

    print(f"XOR Gate / attempt={n} / seed={seed}")
    for epoch, loss in history:
        print(f"\t epoch: {epoch}, loss: {loss}")

    print()
    print(f"\t0 XOR 0 = {model.forward(np.array([0, 0]))}")
    print(f"\t0 XOR 1 = {model.forward(np.array([0, 1]))}")
    print(f"\t1 XOR 0 = {model.forward(np.array([1, 0]))}")
    print(f"\t1 XOR 1 = {model.forward(np.array([1, 1]))}")

def xor_loss(features, targets, hidden_weights, hidden_bias, output_weights, output_bias, activation, loss):
    hidden = activation(features @ hidden_weights + hidden_bias)
    y_pred = activation(hidden @ output_weights + output_bias)
    return loss(targets, y_pred)

def train(
        model: Xor,
        dataset: list,
        learning_rate: float,
        num_epochs: int,
        log_every: int = 1,
        loss=binary_cross_entropy) -> list[tuple[int, float]]:

    features = np.array([x for x, _ in dataset])
    targets = np.array([y for _, y in dataset])

    result = []

    for epoch in range(1, num_epochs + 1):
        hidden_weight_grad = numerical_gradient(
            lambda weights: xor_loss(features, targets, weights, model.hidden_bias, model.output_weights, model.output_bias, model.activation, loss),
            model.hidden_weights)
        hidden_bias_grad = numerical_gradient(
            lambda bias: xor_loss(features, targets, model.hidden_weights, bias, model.output_weights, model.output_bias, model.activation, loss),
            model.hidden_bias)

        output_weight_grad = numerical_gradient(
            lambda weights: xor_loss(features, targets, model.hidden_weights, model.hidden_bias, weights, model.output_bias, model.activation, loss),
            model.output_weights)

        output_bias_grad = numerical_gradient(
            lambda bias: xor_loss(features, targets, model.hidden_weights, model.hidden_bias, model.output_weights, bias[0], model.activation, loss),
            np.array([model.output_bias]))[0]

        model.hidden_weights = gradient_descent_step(model.hidden_weights, hidden_weight_grad, learning_rate)
        model.hidden_bias = gradient_descent_step(model.hidden_bias, hidden_bias_grad, learning_rate)

        model.output_weights = gradient_descent_step(model.output_weights, output_weight_grad, learning_rate)
        model.output_bias = gradient_descent_step(model.output_bias, output_bias_grad, learning_rate)

        if log_every == 1 or (epoch % log_every) == 0 or epoch == num_epochs:
            result.append((epoch, xor_loss(features, targets, model.hidden_weights, model.hidden_bias, model.output_weights, model.output_bias, model.activation, loss)))

    return result


if __name__ == "__main__":
    main()