from dl_lib.engine.value import Value
from dl_lib.engine.mlp.mlp import MLP

def test_init_when_constructed_then_has_one_layer_per_output_size():
    # Arrange
    expected = 2

    # Act
    actual = len(MLP(3, [4, 1]).layers)

    # Assert
    assert actual == expected

def test_init_when_constructed_then_each_layers_input_size_matches_previous_output():
    # Arrange
    mlp = MLP(3, [4, 2, 1])
    expected = [3, 4, 2]

    # Act
    actual = [len(layer.neurons[0].weights) for layer in mlp.layers]

    # Assert
    assert actual == expected

def test_call_when_called_with_multi_neuron_output_layer_then_returns_a_list():
    # Arrange
    mlp = MLP(3, [4, 2])
    x = [Value(1.0), Value(2.0), Value(3.0)]
    expected = 2

    # Act
    actual = mlp(x)

    # Assert
    assert isinstance(actual, list)
    assert len(actual) == expected

def test_call_when_called_with_single_neuron_output_layer_then_returns_a_bare_value():
    # Arrange
    mlp = MLP(3, [4, 1])
    x = [Value(1.0), Value(2.0), Value(3.0)]

    # Act
    actual = mlp(x)

    # Assert
    assert isinstance(actual, Value)

def test_parameters_when_parameters_called_then_returns_parameters_from_every_layer():
    # Arrange
    mlp = MLP(3, [4, 1])
    expected = [*mlp.layers[0].parameters(), *mlp.layers[1].parameters()]

    # Act
    actual = mlp.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_parameters_called_then_count_matches_sum_of_layer_counts():
    # Arrange
    mlp = MLP(3, [4, 4, 1])
    expected = sum(len(layer.parameters()) for layer in mlp.layers)

    # Act
    actual = len(mlp.parameters())

    # Assert
    assert actual == expected
