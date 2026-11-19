import pytest
import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.functional import forward
from dl_lib.activations.functional import sigmoid

# Constructor

def test_construction_when_use_bias_is_false_then_bias_is_zero():
    # Arrange
    n_inputs = 2
    expected_bias = 0.0

    # Act
    actual = Perceptron(n_inputs, use_bias=False, seed=42)

    # Assert
    assert actual.weights.shape == (n_inputs,)
    assert actual.use_bias == False
    assert actual.bias == expected_bias

def test_construction_when_use_bias_is_true_then_bias_is_drawn_from_the_given_range():
    # Arrange
    n_inputs = 2
    low = 0.0
    high = 10.0

    # Act
    actual = Perceptron(n_inputs, low=low, high=high, use_bias=True, seed=42)

    # Assert
    assert actual.use_bias
    assert actual.bias >= low
    assert actual.bias < high

def test_construction_when_seed_is_fixed_then_weights_are_reproducible():
    # Arrange
    seed = 42

    # Act
    first = Perceptron(3, seed=seed)
    second = Perceptron(3, seed=seed)

    # Assert
    np.testing.assert_array_equal(first.weights, second.weights)

# Forward

def test_forward_when_called_then_output_is_finite():
    # Arrange
    model = Perceptron(2, use_bias=True, seed=42)
    x = np.array([1.0, 0.0])

    # Act
    actual = model.forward(x)

    # Assert
    assert np.isfinite(actual)

def test_forward_when_no_activation_then_matches_the_plain_weighted_sum():
    # Arrange
    model = Perceptron(2, use_bias=True, seed=42)
    x = np.array([1.0, 2.0])
    expected = forward(x, model.weights, model.bias)

    # Act
    actual = model.forward(x)

    # Assert
    assert pytest.approx(actual) == expected

def test_forward_when_an_activation_is_given_then_applies_it():
    # Arrange
    model = Perceptron(
        2, use_bias=True, activation=sigmoid, seed=42
    )
    x = np.array([1.0, 2.0])

    # Act
    actual = model.forward(x)

    # Assert
    assert actual > 0.0
    assert actual < 1.0