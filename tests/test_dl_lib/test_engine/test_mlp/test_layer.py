import random

from dl_lib.engine.value import Value
from dl_lib.engine.mlp.layer import Layer

def test_init_when_constructed_then_has_one_neuron_per_output():
    # Arrange
    expected = 4

    # Act
    actual = len(Layer(3, 4).neurons)

    # Assert
    assert actual == expected

def test_init_when_constructed_with_shared_rng_then_neurons_consume_sequential_draws():
    # Arrange
    rng = random.Random(42)
    expected = []
    for _ in range(2):
        expected.append([rng.uniform(-1, 1) for _ in range(3)])
        expected.append(rng.uniform(-1, 1))

    # Act
    layer = Layer(3, 2, rng=random.Random(42))
    actual = []
    for neuron in layer.neurons:
        actual.append([v.data for v in neuron.weights])
        actual.append(neuron.bias.data)

    # Assert
    assert actual == expected

def test_call_when_called_then_returns_one_output_per_neuron():
    # Arrange
    layer = Layer(3, 4)
    x = [Value(1.0), Value(2.0), Value(3.0)]
    expected = 4

    # Act
    actual = len(layer(x))

    # Assert
    assert actual == expected

def test_call_when_called_on_single_neuron_layer_then_still_returns_a_list():
    # Arrange
    layer = Layer(3, 1)
    x = [Value(1.0), Value(2.0), Value(3.0)]

    # Act
    actual = layer(x)

    # Assert
    assert isinstance(actual, list)
    assert len(actual) == 1

def test_parameters_when_parameters_called_then_returns_parameters_from_every_neuron():
    # Arrange
    layer = Layer(3, 2)
    expected = [
        *layer.neurons[0].parameters(), *layer.neurons[1].parameters()
    ]

    # Act
    actual = layer.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_parameters_called_then_count_matches_neurons_times_their_size():
    # Arrange
    layer = Layer(3, 4)
    expected = 4 * (3 + 1)

    # Act
    actual = len(layer.parameters())

    # Assert
    assert actual == expected
