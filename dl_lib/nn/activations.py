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