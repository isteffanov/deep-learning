from dl_lib.engine.value import Value
from dl_lib.engine.mlp.neuron import Neuron

def main() -> int:

    neuron = Neuron(3)
    print(f"Weights: {neuron.weights}")
    print(f"Bias: {neuron.bias}")

    x = [Value(2.0), Value(3.0), Value(-1.0)]
    res = neuron(x)
    print(f"Neuron(x) = {res}")


    return 0