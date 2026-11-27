import torch

from dl_lib.nn.activations import Sigmoid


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