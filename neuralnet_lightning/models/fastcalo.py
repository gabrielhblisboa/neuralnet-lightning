"""
The FastCalo comparison: four architectures over the same input (PreprocessFastCalo: the 100
norm1 rings followed by the standardised shower shapes), trained under the same splits.

    FastCaloMLP    shallow dense network, the Ringer baseline
    FastCaloMLPRings  the same network on the 100 rings alone (no shower shapes)
    FastCaloCNN1D  1D convolutions along the rings, shower shapes joined at the dense head
    FastCaloKAN    Kolmogorov-Arnold network (B-spline edges)
    FastCaloFTT    FT-Transformer: one token per feature, self-attention across them
"""

from typing import List

import torch
import torch.nn as nn

from neuralnet_lightning.binary.model import BaseBinaryClassifier
from neuralnet_lightning.layers.ft_transformer import FTTransformer
from neuralnet_lightning.layers.kan import KAN
from neuralnet_lightning.models.registry import register_model
from neuralnet_lightning.preprocess.fastcalo import PreprocessFastCalo, PreprocessFastCaloRings


@register_model("FastCaloMLP")
class FastCaloMLP(BaseBinaryClassifier):
    """Ringer baseline: one hidden layer over rings and shower shapes."""

    preprocessor = PreprocessFastCalo

    def build_network(self, n_rings: int = 100, n_shapes: int = 6, hidden: int = 5) -> nn.Module:
        """(Batch, n_rings + n_shapes) -> (Batch, 1) logits."""
        return nn.Sequential(
            nn.Linear(n_rings + n_shapes, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )


@register_model("FastCaloMLPRings")
class FastCaloMLPRings(FastCaloMLP):
    """The Ringer baseline on the 100 norm1 rings alone, without shower shapes."""

    preprocessor = PreprocessFastCaloRings


class RingsCNN1D(nn.Module):
    """Convolutions over the ring profile; the shower shapes join the flattened features."""

    def __init__(self, n_rings: int, n_shapes: int, channels: List[int], kernel_size: int,
                 head: List[int], dropout: float) -> None:
        super().__init__()
        self.n_rings = n_rings
        layers: List[nn.Module] = []
        in_channels, length = 1, n_rings
        for i, out_channels in enumerate(channels):
            layers += [nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
                       nn.BatchNorm1d(out_channels), nn.ReLU()]
            # No pooling after the last block.
            if i < len(channels) - 1:
                layers.append(nn.MaxPool1d(kernel_size=2))
                length //= 2
            in_channels = out_channels
        self.features = nn.Sequential(*layers, nn.Flatten())

        dense: List[nn.Module] = []
        width = in_channels * length + n_shapes
        for i, units in enumerate(head):
            dense += [nn.Linear(width, units), nn.ReLU()]
            if i == 0 and dropout > 0:
                dense.append(nn.Dropout(dropout))
            width = units
        self.head = nn.Sequential(*dense, nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rings, shapes = x[:, :self.n_rings], x[:, self.n_rings:]
        features = self.features(rings.unsqueeze(1))
        return self.head(torch.cat([features, shapes], dim=1))


@register_model("FastCaloCNN1D")
class FastCaloCNN1D(BaseBinaryClassifier):
    """1D CNN along the 100 rings (the radial dE/dr profile), shower shapes at the head."""

    preprocessor = PreprocessFastCalo

    def build_network(self, n_rings: int = 100, n_shapes: int = 6, channels: List[int] = (32, 64),
                      kernel_size: int = 3, head: List[int] = (128, 64), dropout: float = 0.5) -> nn.Module:
        """(Batch, n_rings + n_shapes) -> (Batch, 1) logits."""
        return RingsCNN1D(n_rings, n_shapes, list(channels), kernel_size, list(head), dropout)


@register_model("FastCaloKAN")
class FastCaloKAN(BaseBinaryClassifier):
    """KAN over rings and shower shapes; an input BatchNorm maps the features onto the spline grid."""

    preprocessor = PreprocessFastCalo

    def build_network(self, n_rings: int = 100, n_shapes: int = 6, hidden: List[int] = (16,),
                      grid_size: int = 5, spline_order: int = 3) -> nn.Module:
        """(Batch, n_rings + n_shapes) -> (Batch, 1) logits."""
        n_in = n_rings + n_shapes
        return nn.Sequential(
            nn.BatchNorm1d(n_in),
            KAN([n_in, *hidden, 1], grid_size=grid_size, spline_order=spline_order),
        )


@register_model("FastCaloFTT")
class FastCaloFTT(BaseBinaryClassifier):
    """FT-Transformer: each ring and shower shape is one token."""

    preprocessor = PreprocessFastCalo

    def build_network(self, n_rings: int = 100, n_shapes: int = 6, d_token: int = 32, n_blocks: int = 2,
                      n_heads: int = 4, d_ffn: int = 64, attention_dropout: float = 0.1,
                      ffn_dropout: float = 0.1) -> nn.Module:
        """(Batch, n_rings + n_shapes) -> (Batch, 1) logits."""
        return FTTransformer(n_rings + n_shapes, d_token, n_blocks, n_heads, d_ffn,
                             attention_dropout, ffn_dropout)
