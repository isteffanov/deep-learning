import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train
from dl_lib.perceptron.datasets import and_dataset
from dl_lib.perceptron.functional import numerical_gradient, analytical_gradient, dataset_loss
from dl_lib.activations.functional import sigmoid, sigmoid_derivative
from dl_lib.losses.functional import binary_cross_entropy


def main() -> int:
    dataset = and_dataset()
    features = np.array([x for x, _ in dataset])
    targets = np.array([y for _, y in dataset])

    and_model = Perceptron(n_inputs=2, use_bias=True, low=0, high=1, seed=1, activation=sigmoid)
    history = train(
        and_model,
        and_dataset(),
        learning_rate=0.01,
        num_epochs=100_000,
        loss=binary_cross_entropy)

    def loss_fn_weights(weights: np.ndarray) -> np.float32:
        return dataset_loss(features, targets, weights, and_model.bias, and_model.activation, binary_cross_entropy)

    def loss_fn_bias(bias: np.ndarray) -> np.float32:
        return dataset_loss(features, targets, and_model.weights, bias[0], and_model.activation, binary_cross_entropy)


    num_grad_weights = numerical_gradient(loss_fn_weights, and_model.weights)
    num_grad_bias = numerical_gradient(loss_fn_bias, np.array([and_model.bias]))

    anl_grad_weights, anl_grad_bias = analytical_gradient(dataset, and_model.weights, and_model.bias, sigmoid, sigmoid_derivative, "bce")

    print(f"AND Gate w/ sigmoid")
    print(f"Weights: {and_model.weights}, bias: {and_model.bias}")
    print(f"Numerical Weight Gradients: {num_grad_weights}, Numerical Bias Gradient: {num_grad_bias}")
    print(f"Analytical Weight Gradients: {anl_grad_weights}, Analytical Bias Gradient: {anl_grad_bias}")
    print()
    print(f"Weight Grad Difference: {np.abs(num_grad_weights - anl_grad_weights)}")
    print(f"Bias Grad Difference: {np.abs(num_grad_bias - anl_grad_bias)}")

    return 0

if __name__ == "__main__":
    main()