import torch

from dl_lib.nn.activations import Sigmoid

def main() -> int:

    sigmoid = Sigmoid()
    x = torch.tensor([-100, -10, -5, -2, 0, 2, 5, 10, 100])

    print(f"x: {x}")
    print(f"sigmoid(x): {sigmoid(x)}")

    return 0