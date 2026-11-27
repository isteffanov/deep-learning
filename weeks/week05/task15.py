import torch

from dl_lib.nn.activations import ReLU
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential

class Affine(Module):

    def __init__(self, weights: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.weights = weights
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights * x + self.bias

    def parameters(self) -> list[torch.Tensor]:
        return [self.weights, self.bias]

def main() -> int:

    a1 = Affine(torch.tensor([[1.0, 2.0], [5.0, 6.0]]), torch.tensor([1.0]))
    a2 = Affine(torch.tensor([[3.0, 4.0]]), torch.tensor([1.0]))

    sequential = Sequential(a1, ReLU(), a2)

    print(f"num of learnable tensors: {len(sequential.parameters())}")
    for i, p in enumerate(sequential.parameters()):
        print(f"param[{i}.shape={p.shape}")

    return 0
