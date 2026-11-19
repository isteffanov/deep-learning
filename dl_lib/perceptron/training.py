import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.functional import gradient_descent_step, numerical_gradient, forward, dataset_loss
from dl_lib.losses.functional import mse

def train(
        model: Perceptron,
        dataset: list | np.ndarray,
        learning_rate: float,
        num_epochs: int,
        log_every: int = 1,
        loss = mse) -> list[tuple[int, float]]:
    features = np.array([x for x, _ in dataset])
    targets = np.array([y for _, y in dataset])

    def loss_fn(weights) -> np.float32:
        return dataset_loss(features, targets, weights, model.bias, model.activation, loss)

    def loss_bias(bias: np.ndarray) -> np.float32:
        return dataset_loss(features, targets, model.weights, bias[0], model.activation, loss)

    result = []

    for epoch in range(1, num_epochs + 1):
        weight_grad = numerical_gradient(loss_fn, model.weights)
        bias_grad = numerical_gradient(loss_bias, np.array([model.bias]))

        model.weights = gradient_descent_step(model.weights, weight_grad, learning_rate)
        if model.use_bias:
            model.bias = gradient_descent_step(model.bias, bias_grad, learning_rate)[0]

        if log_every == 1 or (epoch % log_every) == 0 or epoch == num_epochs:
            result.append((epoch, dataset_loss(features, targets, model.weights, model.bias, model.activation, loss)))

    return result
