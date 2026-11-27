from random import Random

from dl_lib.engine.value import Value
from dl_lib.engine.mlp.neuron import Neuron

class Layer:
    def __init__(self, n_inputs: int, n_outputs: int, rng: Random = Random(42)):
        self.neurons = [Neuron(n_inputs, rng) for _ in range(n_outputs)]

    def __call__(self, X: list[Value]) -> list[Value]:
        return [neuron(X) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]