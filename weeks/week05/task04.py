
from dl_lib.engine.value import Value
from dl_lib.engine.mlp.mlp import MLP

def main() -> int:

    mlp = MLP(3, [4, 4, 1])
    inputs = [Value(2.0), Value(3.0), Value(-1)]

    print(f"mlp(inputs) = {mlp(inputs)}")
    print(f"layers: {len(mlp.layers)}")

    return 0