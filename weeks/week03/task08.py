import numpy as np
import matplotlib.pyplot as plt

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train
from dl_lib.perceptron.datasets import and_dataset
from dl_lib.activations.functional import sigmoid

def main() -> int:

    and_model_no_activation = Perceptron(n_inputs=2, use_bias=True, low=0, high=1, seed=1)
    history_no_activation = train(
        and_model_no_activation,
        and_dataset(),
        learning_rate=0.01,
        num_epochs=100_000)

    and_model_activation = Perceptron(n_inputs=2, use_bias=True, low=0, high=1, seed=1, activation=sigmoid)
    history_activation= train(
        and_model_activation,
        and_dataset(),
        learning_rate=0.01,
        num_epochs=100_000)

    print(f"No activation: final loss {history_no_activation[-1][1]}")
    print(f"\t0 AND 0 = {and_model_no_activation.forward(np.array([0, 0])):4f}")
    print(f"\t0 AND 1 = {and_model_no_activation.forward(np.array([0, 1])):4f}")
    print(f"\t1 AND 0 = {and_model_no_activation.forward(np.array([1, 0])):4f}")
    print(f"\t1 AND 1 = {and_model_no_activation.forward(np.array([1, 1])):4f}")
    print()

    print(f"Sigmoid activation: final loss {history_activation[-1][1]}")
    print(f"\t0 AND 0 = {and_model_activation.forward(np.array([0, 0])):4f}")
    print(f"\t0 AND 1 = {and_model_activation.forward(np.array([0, 1])):4f}")
    print(f"\t1 AND 0 = {and_model_activation.forward(np.array([1, 0])):4f}")
    print(f"\t1 AND 1 = {and_model_activation.forward(np.array([1, 1])):4f}")


    epochs_no_activation = list(map(lambda x: x[0], history_no_activation))
    losses_no_activation = list(map(lambda x: x[1], history_no_activation))

    epochs_activation = list(map(lambda x: x[0], history_activation))
    losses_activation = list(map(lambda x: x[1], history_activation))

    plt.plot(epochs_no_activation, losses_no_activation)
    plt.plot(epochs_activation, losses_activation)
    plt.xlabel("Epochs")
    plt.ylabel("Loss (MSE)")

    plt.title("AND Gate")
    plt.legend(["No Activation", "Sigmoid Activation"])
    plt.grid()

    plt.savefig("plots/week03/task08.png")

    return 0