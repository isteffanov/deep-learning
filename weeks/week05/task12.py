import torch

from dl_lib.nn.activations import ReLU


def main() -> int:
    relu = ReLU()
    x = torch.tensor([-100, -10, -5, -2, 0, 2, 5, 10, 100])

    print(f"x: {x}")
    print(f"relu(x): {relu(x)}")

    return 0