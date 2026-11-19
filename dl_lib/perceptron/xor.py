import numpy as np

from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.functional import initialize_weights
from dl_lib.activations.functional import sigmoid

class Xor(Perceptron):
    def __init__(
        self,
        low: float = 0.0,
        high: float= 1.0,
        seed: int = 0,
        activation=None) -> None:

        # self.hidden_weights_nand = initialize_weights(low, high, 2, seed)
        # self.hidden_bias_nand = initialize_weights(low, high, 1, seed)[0]
        #
        # self.hidden_weights_or = initialize_weights(low, high, 2, seed)
        # self.hidden_bias_or = initialize_weights(low, high, 1, seed)[0]

        super().__init__(2, low=low, high=high, seed=seed, use_bias=True, activation=activation)

        self.hidden_weights = initialize_weights(low, high, 4, seed).reshape((2, 2))
        self.hidden_bias = initialize_weights(low, high, 2, seed)

        self.output_weights = self.weights
        self.output_bias = self.bias

        self.activation = sigmoid

    def forward(self, vector: np.ndarray) -> np.float32:
        # output_nand = self.activation(self.hidden_weights_nand.dot(input) + self.hidden_bias_nand)
        # output_or = self.activation(self.hidden_weights_or.dot(input) + self.hidden_bias_or)

        hidden_output = self.activation(np.dot(vector, self.hidden_weights) + self.hidden_bias)
        return self.activation(np.dot(self.weights, hidden_output) + self.bias)

def forward(model: Xor, x1: float, x2: float) -> np.float32:
    return model.forward(np.array([x1, x2]))
