import torch

from dl_lib.nn.sequential import Sequential
from dl_lib.nn.activations import ReLU, Tanh


def main() -> int:
    x = torch.tensor([-2, 2])
    chain = Sequential(ReLU(), Tanh())

    print(f"x: {x}")
    print(f"chain: {chain(x)}")

    return 0