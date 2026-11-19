import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train
from dl_lib.perceptron.datasets import or_dataset, and_dataset

def main() -> int:

    or_model = Perceptron(n_inputs=2, use_bias=False, low=0, high=1, seed=1)
    describe_training(or_model, or_dataset(), "OR")
    print()

    and_model = Perceptron(n_inputs=2, use_bias=False, low=0, high=1, seed=1)
    describe_training(and_model, and_dataset(), "AND")

    return 0

def describe_training(model: Perceptron, dataset: list, name: str):
    print(f"{name} GATE")
    print(f"Initial weights: {model.weights}")
    history = train(
        model,
        dataset,
        learning_rate=0.001,
        num_epochs=100_000,
        log_every=10_000)
    for epoch, loss in history:
        print(f"\t Epoch: {epoch}, Loss: {loss:4f}")
    print(f"Final weights: {model.weights}")
    print(f"Predictions:")
    print(f"0 {name} 0 = {model.forward(np.array([0, 0])):4f}")
    print(f"0 {name} 1 = {model.forward(np.array([0, 1])):4f}")
    print(f"1 {name} 0 = {model.forward(np.array([1, 0])):4f}")
    print(f"1 {name} 1 = {model.forward(np.array([1, 1])):4f}")

if __name__ == "__main__":
    main()