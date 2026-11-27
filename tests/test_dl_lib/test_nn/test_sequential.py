import pytest

import torch

from dl_lib.nn.activations import ReLU, Sigmoid, Tanh
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


class _ParamModule(Module):
    def __init__(self, param: torch.Tensor) -> None:
        self.param = param

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def parameters(self) -> "list[torch.Tensor]":
        return [self.param]


def test_init_when_constructed_then_stores_the_given_modules_in_order():
    # Arrange
    relu = ReLU()
    tanh = Tanh()
    expected = [relu, tanh]

    # Act
    actual = Sequential(relu, tanh).modules

    # Assert
    assert actual == expected

def test_init_when_constructed_with_no_modules_then_modules_list_is_empty():
    # Arrange
    expected = []

    # Act
    actual = Sequential().modules

    # Assert
    assert actual == expected

def test_forward_when_called_then_chains_modules_in_order():
    # Arrange
    sequential = Sequential(ReLU(), Tanh())
    x = torch.tensor([-2.0, 2.0])
    expected = torch.tanh(torch.tensor([0.0, 2.0]))

    # Act
    actual = sequential(x)

    # Assert
    assert torch.allclose(actual, expected)

def test_forward_when_modules_reordered_then_output_reflects_the_new_order():
    # Arrange
    sequential = Sequential(Tanh(), ReLU())
    x = torch.tensor([-2.0, 2.0])
    expected = torch.max(torch.tanh(x), torch.zeros_like(x))

    # Act
    actual = sequential(x)

    # Assert
    assert torch.allclose(actual, expected)

def test_append_when_called_then_adds_module_to_the_end():
    # Arrange
    sequential = Sequential(ReLU())
    expected = 2

    # Act
    sequential.append(Tanh())

    # Assert
    assert len(sequential.modules) == expected
    assert isinstance(sequential.modules[-1], Tanh)

def test_append_when_called_twice_then_both_modules_are_kept_in_order():
    # Arrange
    sequential = Sequential(ReLU())
    expected = [ReLU, Tanh, Sigmoid]

    # Act
    sequential.append(Tanh())
    sequential.append(Sigmoid())

    # Assert
    assert [type(module) for module in sequential.modules] == expected

def test_extend_when_called_then_adds_every_module_in_order():
    # Arrange
    sequential = Sequential(ReLU())
    expected = [ReLU, Tanh, Sigmoid]

    # Act
    sequential.extend([Tanh(), Sigmoid()])

    # Assert
    assert [type(module) for module in sequential.modules] == expected

def test_extend_when_extended_with_empty_list_then_modules_are_unchanged():
    # Arrange
    sequential = Sequential(ReLU())
    expected = [ReLU]

    # Act
    sequential.extend([])

    # Assert
    assert [type(module) for module in sequential.modules] == expected

def test_insert_when_called_then_places_module_at_the_given_index():
    # Arrange
    sequential = Sequential(ReLU(), Sigmoid())
    expected = [ReLU, Tanh, Sigmoid]

    # Act
    sequential.insert(1, Tanh())

    # Assert
    assert [type(module) for module in sequential.modules] == expected

def test_insert_when_called_with_index_zero_then_places_module_first():
    # Arrange
    sequential = Sequential(ReLU(), Sigmoid())
    expected = [Tanh, ReLU, Sigmoid]

    # Act
    sequential.insert(0, Tanh())

    # Assert
    assert [type(module) for module in sequential.modules] == expected

def test_train_when_called_then_sets_every_module_to_training_mode():
    # Arrange
    relu, tanh = ReLU(), Tanh()
    sequential = Sequential(relu, tanh)
    sequential.eval()

    # Act
    sequential.train()

    # Assert
    assert sequential.training
    assert relu.training
    assert tanh.training

def test_train_when_nested_then_propagates_into_the_inner_sequential():
    # Arrange
    inner = Sequential(ReLU())
    outer = Sequential(inner, Tanh())
    outer.eval()

    # Act
    outer.train()

    # Assert
    assert inner.training
    assert inner.modules[0].training

def test_eval_when_called_then_sets_every_module_to_evaluation_mode():
    # Arrange
    relu, tanh = ReLU(), Tanh()
    sequential = Sequential(relu, tanh)

    # Act
    sequential.eval()

    # Assert
    assert not sequential.training
    assert not relu.training
    assert not tanh.training

def test_eval_when_nested_then_propagates_into_the_inner_sequential():
    # Arrange
    inner = Sequential(ReLU())
    outer = Sequential(inner, Tanh())

    # Act
    outer.eval()

    # Assert
    assert not inner.training
    assert not inner.modules[0].training

def test_parameters_when_called_then_collects_parameters_from_every_module_in_order():
    # Arrange
    first = torch.tensor([1.0])
    second = torch.tensor([2.0])
    sequential = Sequential(_ParamModule(first), ReLU(), _ParamModule(second))
    expected = [first, second]

    # Act
    actual = sequential.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_no_module_owns_parameters_then_returns_empty_list():
    # Arrange
    sequential = Sequential(ReLU(), Tanh())
    expected = []

    # Act
    actual = sequential.parameters()

    # Assert
    assert actual == expected

def test_parameters_when_nested_sequential_modules_then_returns_flattened_list():
    # Arrange
    first = torch.tensor([1.0])
    second = torch.tensor([2.0])
    third = torch.tensor([3.0])

    nested_seq = Sequential(_ParamModule(first), ReLU(), _ParamModule(second))
    sequential = Sequential(Tanh(), nested_seq, ReLU(), _ParamModule(third))
    expected = [first, second, third]

    # Act
    actual = sequential.parameters()

    # Assert
    assert actual == expected