import torch

from dl_lib.nn.module import Module


class Sequential(Module):

    def __init__(self, *modules: Module):
        super().__init__()
        self.modules = list(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tensor = x.clone()
        for module in self.modules:
            tensor = module(tensor)

        return tensor

    def append(self, module: Module) -> None:
        self.modules.append(module)

    def extend(self, modules: list[Module]) -> None:
        self.modules.extend(modules)

    def insert(self, index: int, module: Module) -> None:
        self.modules.insert(index, module)

    def train(self) -> Module:
        self.training = True
        for module in self.modules:
            module.train()

        return self

    def eval(self) -> Module:
        self.training = False
        for module in self.modules:
            module.eval()

        return self

    def parameters(self) -> list[torch.Tensor]:
        return [p for module in self.modules for p in module.parameters()]