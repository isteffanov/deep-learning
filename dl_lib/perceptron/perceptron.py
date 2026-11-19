import numpy as np

from dl_lib.perceptron.functional import initialize_weights

class Perceptron:
    def __init__(
            self,
            n_inputs: int,
            low: float = 0.0,
            high: float = 10.0,
            seed: int | None = None,
            use_bias:bool = False,
            activation = None) -> None:

        self.n_inputs = n_inputs
        self.use_bias = use_bias

        self.weights = initialize_weights(low, high, n_inputs, seed)
        self.bias = 0.0 if not use_bias else initialize_weights(low, high, 1, seed)[0]

        self.activation = (lambda x: x) if (activation is None) else activation

    def forward(self, vector: np.ndarray) -> np.ndarray:
        return self.activation(np.dot(self.weights, vector) + self.bias)

