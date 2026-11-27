import torch

from dl_lib.nn.activations import Sigmoid, Tanh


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