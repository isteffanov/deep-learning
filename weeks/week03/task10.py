import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.activations.functional import sigmoid
from dl_lib.perceptron.training import train
from dl_lib.perceptron.datasets import nand_dataset
from dl_lib.losses.functional import binary_cross_entropy

def main() -> int:
    nand_model = Perceptron(n_inputs=2, use_bias=True, low=0, high=1, seed=1, activation=sigmoid)
    history = train(
        nand_model,
        nand_dataset(),
        learning_rate=0.1,
        num_epochs=100_000,
        log_every=10_000,
        loss=binary_cross_entropy,
    )

    print("NAND Gate - with sigmoid and binary cross entropy")
    for epoch, loss in history:
        print(f"epoch: {epoch}, loss: {loss}")

    print()
    print(f"Final weights: {nand_model.weights}")
    print(f"Final bias: {nand_model.bias}")
    print("Predictions:")
    print(f"\t0 NAND 0 = {nand_model.forward(np.array([0, 0])):4f}")
    print(f"\t0 NAND 1 = {nand_model.forward(np.array([0, 1])):4f}")
    print(f"\t1 NAND 0 = {nand_model.forward(np.array([1, 0])):4f}")
    print(f"\t1 NAND 1 = {nand_model.forward(np.array([1, 1])):4f}")

    return 0