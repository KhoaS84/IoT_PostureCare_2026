"""Lightweight PyTorch KAN (efficient-kan B-Spline) and MLP models for Upper-Body Posture Recognition.

Implements:
- KANLinear: phi(x) = w_b * SiLU(x) + w_s * BSpline(x) (Liu et al., 2024; Carneros-Prado et al., IEEE Access 2024)
- UpperBodyKAN: 1-hidden-layer compact KAN (~2.5K-4K params, <0.02 ms/frame on CPU, ONNX-exportable)
- UpperBodyMLP: 3-hidden-layer MLP baseline matching Carneros-Prado et al. (2024)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    """Efficient B-Spline Kolmogorov-Arnold Linear layer (pure PyTorch, ONNX-compatible)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 3,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: tuple[float, float] = (-2.5, 2.5),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        ).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5)
                * self.scale_noise
                / self.grid_size
            )
            # Small smooth spline weight initialization
            nn.init.normal_(self.spline_weight, mean=0.0, std=self.scale_spline * 0.08)
            _ = noise

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Compute B-spline basis values of shape (batch, in_features, grid_size + spline_order)."""
        x_exp = x.unsqueeze(-1)  # (B, in, 1)
        grid = self.grid         # (in, grid_size + 2*order + 1)
        bases = ((x_exp >= grid[:, :-1]) & (x_exp < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            denom1 = grid[:, k:-1] - grid[:, : -(k + 1)]
            denom2 = grid[:, k + 1 :] - grid[:, 1:-k]
            term1 = ((x_exp - grid[:, : -(k + 1)]) / denom1) * bases[:, :, :-1]
            term2 = ((grid[:, k + 1 :] - x_exp) / denom2) * bases[:, :, 1:]
            bases = term1 + term2
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        splines = self.b_splines(x).reshape(x.size(0), -1)
        spline_w = self.spline_weight.reshape(self.out_features, -1)
        spline_out = F.linear(splines, spline_w)
        return base_out + spline_out

    def regularization_loss(self, l1_weight: float = 1e-4) -> torch.Tensor:
        return l1_weight * self.spline_weight.abs().mean()


class UpperBodyKAN(nn.Module):
    """Compact 1-hidden-layer KAN for Upper-Body Sitting Posture Recognition."""

    def __init__(
        self,
        in_features: int = 27,
        hidden_dim: int = 16,
        num_classes: int = 5,
        grid_size: int = 3,
        spline_order: int = 3,
    ) -> None:
        super().__init__()
        self.layer1 = KANLinear(in_features, hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.layer2 = KANLinear(hidden_dim, num_classes, grid_size=grid_size, spline_order=spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        return self.layer2(h)

    def reg_loss(self) -> torch.Tensor:
        return self.layer1.regularization_loss() + self.layer2.regularization_loss()


class UpperBodyMLP(nn.Module):
    """3-hidden-layer MLP baseline matching Carneros-Prado et al. (IEEE Access 2024)."""

    def __init__(
        self,
        in_features: int = 27,
        hidden_dim: int = 51,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
