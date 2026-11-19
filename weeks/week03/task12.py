import numpy as np

from dl_lib.perceptron.functional import numerical_gradient, gradient_descent_step
from dl_lib.perceptron.datasets import square_dataset
from dl_lib.perceptron.square import Square
from dl_lib.losses.functional import mse

# notes:
# - sigmoid in the output activation does not work for regression
# - one can specify several activation for different layers
# - non-linear activations are useful in the hidden layers to introduce non-linearity, relu does not help there
# - learning rate needs tweaking
def main() -> int:

    dataset = square_dataset(-8, 8)

    model = Square(hidden_dim=12, seed=1)
    history = train(model, dataset, learning_rate=0.01, num_epochs=80_000, log_every=10_000, loss=mse)

    print("Square model")
    for epoch, loss in history:
        print(f"\tEpoch {epoch}, loss: {loss}")

    print()
    print("Predictions:")
    for i in [-8, -7, -2, 0, 2, 7, 8]:
        print(f"\t model({i})={model.forward(i)}; {i}^2={i ** 2}")

    return 0

def square_loss(features, targets, hidden_weights, hidden_bias, output_weights, output_bias, hidden_activation, output_activation, loss):
    hidden = hidden_activation(np.dot(features, hidden_weights) + hidden_bias)
    y_pred = output_activation(np.dot(hidden, output_weights) + output_bias)
    return loss(targets, y_pred)

def train(model: Square, dataset, learning_rate: float, num_epochs: int, log_every, loss):
    features = np.array([x for x, _ in dataset]).reshape(-1, 1)
    targets = np.array([y for _, y in dataset])

    result = []

    for epoch in range(1, num_epochs + 1):
        hidden_weight_grad = numerical_gradient(
            lambda weights: square_loss(features, targets, weights, model.hidden_bias, model.output_weights, model.output_bias, model.hidden_activation, model.activation, loss),
            model.hidden_weights)
        hidden_bias_grad = numerical_gradient(
            lambda bias: square_loss(features, targets, model.hidden_weights, bias, model.output_weights, model.output_bias, model.hidden_activation,  model.activation, loss),
            model.hidden_bias)

        output_weight_grad = numerical_gradient(
            lambda weights: square_loss(features, targets, model.hidden_weights, model.hidden_bias, weights, model.output_bias, model.hidden_activation, model.activation, loss),
            model.output_weights)

        output_bias_grad = numerical_gradient(
            lambda bias: square_loss(features, targets, model.hidden_weights, model.hidden_bias, model.output_weights, bias[0], model.hidden_activation, model.activation, loss),
            np.array([model.output_bias]))[0]

        model.hidden_weights = gradient_descent_step(model.hidden_weights, hidden_weight_grad, learning_rate)
        model.hidden_bias = gradient_descent_step(model.hidden_bias, hidden_bias_grad, learning_rate)

        model.output_weights = gradient_descent_step(model.output_weights, output_weight_grad, learning_rate)
        model.output_bias = gradient_descent_step(model.output_bias, output_bias_grad, learning_rate)

        if log_every == 1 or (epoch % log_every) == 0 or epoch == num_epochs:
            result.append((epoch, square_loss(features, targets, model.hidden_weights, model.hidden_bias, model.output_weights, model.output_bias, model.hidden_activation, model.activation, loss)))

    return result

if __name__ == "__main__":
    main()