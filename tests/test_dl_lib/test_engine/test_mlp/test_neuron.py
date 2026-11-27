import pytest
import random

from dl_lib.engine.value import Value
from dl_lib.engine.mlp.neuron import Neuron

def test_init_when_constructed_then_has_one_weight_per_input():
    # Arrange
    expected = 3

    # Act
    actual = len(Neuron(3).weights)

    # Assert
    assert actual == expected

def test_init_when_constructed_with_seeded_rng_then_weights_match_uniform_draws():
    # Arrange
    rng = random.Random(42)
    expected = [rng.uniform(-1, 1), rng.uniform(-1, 1)]

    # Act
    actual = [w.data for w in Neuron(2, rng=random.Random(42)).weights]

    # Assert
    assert actual == expected

def test_init_when_constructed_with_seeded_rng_then_bias_matches_next_uniform_draw():
    # Arrange
    rng = random.Random(42)
    rng.uniform(-1, 1)
    rng.uniform(-1, 1)
    expected = rng.uniform(-1, 1)

    # Act
    actual = Neuron(2, rng=random.Random(42)).bias.data

    # Assert
    assert actual == expected

def test_call_when_called_then_output_matches_hand_calculation():
    # Arrange
    neuron = Neuron(2, rng=random.Random(42))
    x = [Value(1.0), Value(2.0)]
    expected = -0.968717830476061

    # Act
    actual = neuron(x).data

    # Assert
    assert pytest.approx(actual) == expected

def test_call_when_called_then_output_is_a_value():
    # Arrange
    neuron = Neuron(2)
    x = [Value(1.0), Value(2.0)]

    # Act
    actual = neuron(x)

    # Assert
    assert isinstance(actual, Value)

def test_parameters_when_parameters_called_then_returns_weights_then_bias():
    # Arrange
    neuron = Neuron(2)
    expected = [*neuron.weights, neuron.bias]

    # Act
    actual = neuron.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_parameters_called_then_count_matches_inputs_plus_bias():
    # Arrange
    neuron = Neuron(5)
    expected = 6

    # Act
    actual = len(neuron.parameters())

    # Assert
    assert actual == expected
