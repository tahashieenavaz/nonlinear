import torch
from nonlinear import StochasticActivationFunction


class SwitchPath(StochasticActivationFunction):
    def __init__(self, *, alpha: float = 0.1):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            mask = torch.empty_like(x).bernoulli_(self.alpha)
            positive_relu = torch.nn.functional.relu(x)
            negative_relu = torch.nn.functional.relu(-x)
            return (1 - mask) * positive_relu + mask * negative_relu
        else:
            return (1 - self.alpha) * torch.relu(x) + self.alpha * torch.relu(-x)

    def set_alpha(self, alpha: float) -> None:
        self.alpha = alpha
