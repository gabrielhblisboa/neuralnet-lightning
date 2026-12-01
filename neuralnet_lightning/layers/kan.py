"""
Kolmogorov-Arnold Network layers with vectorised B-splines, after efficient-kan
(https://github.com/Blealtan/efficient-kan, MIT licence).

Each edge (i -> j) carries a learnable univariate function
    phi_ji(x) = w_base_ji * silu(x) + w_scale_ji * sum_k c_jik B_k(x)
with B_k the order-`spline_order` B-splines on a uniform grid of `grid_size` intervals over
`grid_range` (extended by `spline_order` knots on each side). All basis functions of a batch
are evaluated at once, so a layer costs a few dense matrix products instead of a Python loop
over edges.
"""

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    """One KAN layer: (Batch, in_features) -> (Batch, out_features)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-1.0, 1.0),
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        step = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * step + grid_range[0]
        self.register_buffer("grid", knots.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * scale_base)
        nn.init.normal_(self.spline_weight, std=scale_noise / grid_size)
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * scale_spline)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """B-spline bases of every input: (Batch, in) -> (Batch, in, grid_size + spline_order)."""
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)]) * bases[:, :, :-1]
            right = (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k]) * bases[:, :, 1:]
            bases = left + right
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(F.silu(x), self.base_weight)
        spline_weight = (self.spline_weight * self.spline_scaler.unsqueeze(-1)).view(self.out_features, -1)
        spline = F.linear(self.b_splines(x).view(x.size(0), -1), spline_weight)
        return base + spline


class KAN(nn.Sequential):
    """A stack of KANLinear layers over `widths`, e.g. [106, 16, 1]."""

    def __init__(self, widths: Sequence[int], grid_size: int = 5, spline_order: int = 3) -> None:
        if len(widths) < 2:
            raise ValueError(f"❌ A KAN needs at least an input and an output width (got {list(widths)}).")
        super().__init__(*[KANLinear(n_in, n_out, grid_size, spline_order)
                           for n_in, n_out in zip(widths[:-1], widths[1:])])
