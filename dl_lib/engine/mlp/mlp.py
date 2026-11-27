from copy import deepcopy
from random import Random

from dl_lib.engine.value import Value
from dl_lib.engine.mlp.layer import Layer

class MLP:
    def __init__(self, n_inputs: int, n_outputs: list[int], rng: Random = Random(42)):
        inputs = deepcopy(n_outputs)
        inputs.insert(0, n_inputs)
        inputs.pop()

        self.layers = []
        for inp, out in zip(inputs, n_outputs):
            self.layers.append(Layer(inp, out, rng))

    def __call__(self, inputs: list[Value]) -> list[Value] | Value:
        for layer in self.layers:
            inputs = layer(inputs)

        if len(inputs) == 1:
            return inputs[0]
        else:
            return inputs

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]
