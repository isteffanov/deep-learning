import torch

from dl_lib.nn.activations import Tanh


def main() -> int:
    tanh = Tanh()
    x = torch.tensor([-100, -10, -5, -2, 0, 2, 5, 10, 100])

    print(f"x: {x}")
    print(f"tang(x): {tanh(x)}")

    return 0