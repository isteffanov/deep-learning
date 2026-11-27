from random import Random

from dl_lib.engine.value import Value

class Neuron:
    def __init__(self, n_inputs: int, rng = Random(42)):
        self.weights = [Value(rng.uniform(-1, 1)) for _ in range(n_inputs)]
        self.bias = Value(rng.uniform(-1, 1))

    def __call__(self, X: list[Value]) -> Value:
        dot_product = 0
        for w, x in zip(self.weights, X):
            dot_product += (w * x)
        return Value.tanh(dot_product + self.bias)

    def parameters(self) -> list[Value]:
        res = []
        for w in self.weights:
            res.append(w)

        res.append(self.bias)
        return res