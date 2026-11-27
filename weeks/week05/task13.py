import torch

from dl_lib.nn.activations import LeakyReLU


def main() -> int:
    leaky_relu = LeakyReLU(negative_slope=0.1)
    x = torch.tensor([-100, -10, -5, -2, 0, 2, 5, 10, 100])

    print(f"x: {x}")
    print(f"leaky_relu(x): {leaky_relu(x)}")

    return 0