import numpy as np
from functools import partial

from dl_lib.perceptron.xor import Xor, forward
from dl_lib.perceptron.functional import gradient_descent_step, numerical_gradient
from dl_lib.losses.functional import binary_cross_entropy
from dl_lib.perceptron.datasets import xor_dataset

def _loss_given(
    model: Xor,
    dataset: list[tuple[np.ndarray, float]],
    targets: np.ndarray,
    param_name: str,
    param: np.ndarray | float,
) -> np.float32:
    original = getattr(model, param_name)
    setattr(model, param_name, param)
    predictions = np.array([model.forward(x) for x, _ in dataset])
    setattr(model, param_name, original)
    return binary_cross_entropy(targets, predictions)


def _loss_given_output_bias(
    model: Xor,
    dataset: list[tuple[np.ndarray, float]],
    targets: np.ndarray,
    bias: np.ndarray,
) -> np.float32:
    return _loss_given(model, dataset, targets, "output_bias", float(bias[0]))


def _current_loss(
    model: Xor, dataset: list[tuple[np.ndarray, float]], targets: np.ndarray
) -> np.float32:
    predictions = np.array([model.forward(x) for x, _ in dataset])
    return binary_cross_entropy(targets, predictions)


def test_init_when_called_then_builds_two_hidden_units_and_one_output_unit():
    # Arrange / Act
    model = Xor(seed=42)

    # Assert
    assert model.hidden_weights.shape == (2, 2)
    assert model.hidden_bias.shape == (2,)
    assert model.output_weights.shape == (2,)
    assert isinstance(model.output_bias, float)


def test_forward_when_called_then_output_is_a_probability():
    # Arrange
    model = Xor(seed=42)
    x = np.array([1.0, 0.0])

    # Act
    actual = model.forward(x)

    # Assert
    assert actual > 0.0
    assert actual < 1.0

def test_module_forward_when_called_then_matches_the_models_own_forward():
    # Arrange
    model = Xor(seed=42)
    x1, x2 = 1.0, 0.0
    expected = model.forward(np.array([x1, x2]))

    # Act
    actual = forward(model, x1, x2)

    # Assert
    assert actual == expected

def test_training_when_a_single_gradient_descent_step_is_applied_to_the_hidden_weights_then_loss_decreases():
    # Arrange
    model = Xor(seed=42)
    dataset = xor_dataset()
    targets = np.array([y for _, y in dataset])
    learning_rate = 0.5
    hidden_weights_loss = partial(
        _loss_given, model, dataset, targets, "hidden_weights"
    )

    initial_loss = _current_loss(model, dataset, targets)

    # Act
    gradient = numerical_gradient(
        hidden_weights_loss, model.hidden_weights
    )
    model.hidden_weights = gradient_descent_step(
        model.hidden_weights, gradient, learning_rate
    )
    final_loss = _current_loss(model, dataset, targets)

    # Assert
    assert final_loss < initial_loss

def test_training_when_trained_for_a_few_steps_then_loss_decreases():
    # Arrange
    model = Xor(seed=42)
    dataset = xor_dataset()
    targets = np.array([y for _, y in dataset])
    learning_rate = 0.5
    epochs = 20

    initial_loss = _current_loss(model, dataset, targets)

    # Act
    for _ in range(epochs):
        for param_name in ("hidden_weights", "hidden_bias", "output_weights"):
            param = getattr(model, param_name)
            gradient = numerical_gradient(
                partial(_loss_given, model, dataset, targets, param_name), param
            )
            setattr(
                model,
                param_name,
                gradient_descent_step(param, gradient, learning_rate),
            )
        bias_array = np.array([model.output_bias])
        gradient = numerical_gradient(
            partial(_loss_given_output_bias, model, dataset, targets),
            bias_array,
        )
        model.output_bias = gradient_descent_step(
            bias_array, gradient, learning_rate
        )[0]

    final_loss = _current_loss(model, dataset, targets)

    # Assert
    assert final_loss < initial_loss