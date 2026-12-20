from collections.abc import Sequence

import torch
from torch import Tensor, nn


def _field_network(inputs: int, width: int, depth: int) -> nn.Sequential:
    if min(width, depth) < 1:
        raise ValueError("width and depth must be positive")
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(inputs, width), nn.Tanh()))
        inputs = width
    layers.append(nn.Linear(width, 5))
    return nn.Sequential(*layers)


class LocalOperator(nn.Module):
    """Conditional SWRO field in normalized (u, v, w, p, c) order."""

    def __init__(self, width: int = 128, depth: int = 4, condition_dim: int = 8):
        super().__init__()
        self.net = _field_network(3 + condition_dim, width, depth)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        return self.net(torch.cat((x, c.expand(x.shape[0], -1)), dim=-1))


class ResidualNet(nn.Module):
    def __init__(self, width: int = 100, depth: int = 3, condition_dim: int = 8):
        super().__init__()
        self.net = _field_network(3 + condition_dim + 5, width, depth)
        # The first prediction equals the inherited field.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, c: Tensor, inherited: Tensor) -> Tensor:
        return self.net(torch.cat((x, c.expand(x.shape[0], -1), inherited), dim=-1))


class FrozenMixture(nn.Module):
    """Freeze the supplied operators in place and keep spatial derivatives."""

    def __init__(self, operators: Sequence[LocalOperator], alpha: Tensor | Sequence[float]):
        super().__init__()
        if not operators:
            raise ValueError("At least one operator is required")
        ref = next(operators[0].parameters())
        weights = torch.as_tensor(alpha, device=ref.device, dtype=ref.dtype).detach().clone()
        if weights.shape != (len(operators),):
            raise ValueError("Expected one weight per operator")
        if (weights < 0).any() or not torch.isclose(weights.sum(), weights.new_tensor(1.0)):
            raise ValueError("Inheritance weights must be nonnegative and sum to one")
        self.register_buffer("alpha", weights)
        self.operators = nn.ModuleList(operators)
        self.operators.requires_grad_(False)
        self.operators.zero_grad(set_to_none=True)
        self.eval()

    def components(self, x: Tensor, c: Tensor) -> Tensor:
        return torch.stack([operator(x, c) for operator in self.operators])

    def combine(self, fields: Tensor) -> Tensor:
        return (self.alpha[:, None, None] * fields).sum(dim=0)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        return self.combine(self.components(x, c))


class AdaptedModel(nn.Module):
    def __init__(self, mixture: FrozenMixture, residual: ResidualNet):
        super().__init__()
        self.mixture = mixture
        self.residual = residual

    def parts(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        inherited = self.mixture(x, c)
        correction = self.residual(x, c, inherited)
        return inherited + correction, correction

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        return self.parts(x, c)[0]
