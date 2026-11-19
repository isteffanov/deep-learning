import numpy as np

from dl_lib.activations.functional import  relu, tanh
from dl_lib.perceptron.functional import initialize_weights

class Square:
    def __init__(
        self,
        hidden_dim: int,
        low: float= -1.0,
        high: float= 1.0,
        seed: int = 0,
        hidden_activation = tanh,
        activation = lambda x: x) -> None:

        self.hidden_dim = hidden_dim
        self.hidden_weights = initialize_weights(low, high, hidden_dim, seed).reshape(1, -1) # (1, dim)
        self.hidden_bias = initialize_weights(low, high, hidden_dim, seed) # (dim, )

        self.output_weights = initialize_weights(low, high, hidden_dim, seed) # (dim, )
        self.output_bias = initialize_weights(low, high, 1, seed)[0] # (1,)

        self.hidden_activation = hidden_activation
        self.activation = activation

    def forward(self, x: float) -> float:
        hidden = self.hidden_activation(np.dot(x, self.hidden_weights) + self.hidden_bias)
        y_pred = self.activation(np.dot(hidden, self.output_weights) + self.output_bias)
        return y_pred
