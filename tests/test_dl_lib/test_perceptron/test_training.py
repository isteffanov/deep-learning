import pytest

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train
from dl_lib.perceptron.datasets import and_dataset, or_dataset
from dl_lib.activations.functional import sigmoid
from dl_lib.losses.functional import binary_cross_entropy

def test_training_when_called_then_loss_decreases():
    # Arrange
    model = Perceptron(2, low=-1.0, high=1.0, use_bias=True, seed=42)
    dataset = and_dataset()
    learning_rate = 0.1
    epochs = 50

    # Act
    history = train(model, dataset, learning_rate, epochs)

    # Assert
    initial_loss = history[0][1]
    final_loss = history[-1][1]
    assert final_loss < initial_loss

def test_training_when_bce_loss_given_then_loss_decreases():
    # Arrange
    model = Perceptron(
        2,
        low=-1.0,
        high=1.0,
        use_bias=True,
        activation=sigmoid,
        seed=42,
    )
    dataset = and_dataset()
    learning_rate = 0.1
    epochs = 50

    # Act
    history = train(
        model,
        dataset,
        learning_rate,
        epochs,
        loss=binary_cross_entropy,
    )

    # Assert
    initial_loss = history[0][1]
    final_loss = history[-1][1]
    assert final_loss < initial_loss

def test_training_when_log_every_is_given_then_history_has_one_entry_per_logged_epoch():
    # Arrange
    model = Perceptron(2, use_bias=True, seed=42)
    dataset = and_dataset()
    epochs = 10
    log_every = 2
    expected_logged_epochs = [2, 4, 6, 8, 10]

    # Act
    history = train(
        model, dataset, learning_rate=0.1, num_epochs=epochs, log_every=log_every
    )

    # Assert
    actual_logged_epochs = [epoch for epoch, _ in history]
    assert actual_logged_epochs == expected_logged_epochs

def test_training_when_model_has_no_bias_then_bias_stays_zero():
    # Arrange
    model = Perceptron(2, use_bias=False, seed=42)
    dataset = and_dataset()
    expected_bias = 0.0

    # Act
    train(model, dataset, learning_rate=0.1, num_epochs=10)

    # Assert
    assert model.bias - expected_bias < 0.0001