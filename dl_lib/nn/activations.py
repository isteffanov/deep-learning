import torch

from dl_lib.nn.module import Module

class Sigmoid(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1 / (1 + torch.exp(-x))


class Tanh(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigmoid = Sigmoid()
        return 2 * sigmoid(2 * x) - 1


class ReLU(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


# https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.leaky_relu.html
class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 1.e-2):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.maximum(x, torch.zeros_like(x)) + self.negative_slope * torch.minimum(x, torch.zeros_like(x))