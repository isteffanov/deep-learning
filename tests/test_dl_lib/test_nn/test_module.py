import pytest
import torch

from dl_lib.nn.module import Module


class _DoubleModule(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0


class _NegateModule(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -x


def test_call_when_called_then_delegates_to_forward():
    # Arrange
    module = _DoubleModule()
    x = torch.tensor([1.0, 2.0, 3.0])
    expected = torch.tensor([2.0, 4.0, 6.0])

    # Act
    actual = module(x)

    # Assert
    assert torch.equal(actual, expected)

def test_call_when_subclass_overrides_forward_differently_then_call_uses_that_implementation():
    # Arrange
    module = _NegateModule()
    x = torch.tensor([1.0, -2.0, 3.0])
    expected = torch.tensor([-1.0, 2.0, -3.0])

    # Act
    actual = module(x)

    # Assert
    assert torch.equal(actual, expected)

def test_train_when_called_then_sets_training_to_true():
    # Arrange
    module = _DoubleModule()
    module.training = False

    # Act
    module.train()

    # Assert
    assert module.training

def test_train_when_called_then_returns_self():
    # Arrange
    module = _DoubleModule()

    # Act
    actual = module.train()

    # Assert
    assert actual is module

def test_eval_when_called_then_sets_training_to_false():
    # Arrange
    module = _DoubleModule()

    # Act
    module.eval()

    # Assert
    assert not module.training

def test_eval_when_called_then_returns_self():
    # Arrange
    module = _DoubleModule()

    # Act
    actual = module.eval()

    # Assert
    assert actual is module

def test_training_when_constructed_then_defaults_to_true():
    # Arrange
    module = _DoubleModule()

    # Act
    actual = module.training

    # Assert
    assert actual

def test_training_when_one_module_is_set_to_eval_then_another_instance_still_defaults_to_true():
    # Arrange
    first = _DoubleModule()
    second = _DoubleModule()
    first.eval()

    # Act
    actual = second.training

    # Assert
    assert actual

def test_parameters_when_called_then_returns_empty_list_by_default():
    # Arrange
    module = _DoubleModule()
    expected = []

    # Act
    actual = module.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_called_on_a_different_subclass_then_still_returns_empty_list():
    # Arrange
    module = _NegateModule()
    expected = []

    # Act
    actual = module.parameters()

    # Assert
    assert actual == expected

