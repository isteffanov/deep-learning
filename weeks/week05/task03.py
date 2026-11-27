from dl_lib.engine.value import Value
from dl_lib.engine.mlp.layer import Layer

def main() -> int:
    layer = Layer(3, 4)
    X = [Value(2.0), Value(3.0), Value(-1.0)]
    output = layer(X)

    print(f"layer(X) = {output}")
    print(f"Number of neurons: {len(layer.neurons)}")

    return 0