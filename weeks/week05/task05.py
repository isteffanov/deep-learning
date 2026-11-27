
from dl_lib.engine.mlp.mlp import MLP

def main() -> int:

    mlp = MLP(3, [4, 4, 1])

    print(f"num of parameters: {len(mlp.parameters())}")
    print(f"first three parameters: {mlp.parameters()[:3]}")

    return 0