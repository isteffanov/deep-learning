import torch

from dl_lib.nn.activations import Sigmoid, Tanh, ReLU


def test_sigmoid_call_when_input_is_zero_then_returns_one_half():
    # Arrange
    sigmoid = Sigmoid()
    x = torch.tensor([0.0])
    expected = torch.tensor([0.5])

    # Act
    actual = sigmoid(x)

    # Assert
    assert torch.allclose(actual, expected)

def test_sigmoid_call_when_called_then_matches_torch_sigmoid():
    # Arrange
    sigmoid = Sigmoid()
    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    expected = torch.sigmoid(x)

    # Act
    actual = sigmoid(x)

    # Assert
    assert torch.allclose(actual, expected)

def test_tanh_when_input_is_zero_then_returns_zero():
    # Arrange
    tanh = Tanh()
    x = torch.tensor([0.0])
    expected = torch.tensor([0.0])

    # Act
    actual = tanh(x)

    # Assert
    assert torch.allclose(actual, expected)

def test_tanh_when_called_then_matches_torch_tanh():
    # Arrange
    tanh = Tanh()
    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    expected = torch.tanh(x)

    # Act
    actual = tanh(x)

    # Assert
    assert torch.allclose(actual, expected)


def test_relu_when_input_has_negative_values_then_zeroes_them_out():
    # Arrange
    relu = ReLU()
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    expected = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0])

    # Act
    actual = relu(x)

    # Assert
    assert torch.equal(actual, expected)

def test_relu_when_input_is_all_non_negative_then_leaves_it_unchanged():
    # Arrange
    relu = ReLU()
    x = torch.tensor([0.0, 1.0, 2.0])
    expected = torch.tensor([0.0, 1.0, 2.0])

    # Act
    actual = relu(x)

    # Assert
    assert torch.equal(actual, expected)