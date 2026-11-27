import torch

from dl_lib.nn.module import Module

class Cube(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(x, 3)

def main() -> int:

    cube = Cube()

    x = torch.tensor([1, 2, 3])
    print(f"x: {x}")
    print(f"cube(x): {cube(x)}")

    return 0