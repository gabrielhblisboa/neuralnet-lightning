"""
FT-Transformer (Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data", 2021).

Each scalar feature j becomes a token x_j * W_j + b_j; a learnable [CLS] token is prepended,
the sequence goes through pre-norm Transformer blocks, and the head reads the [CLS] token
(LayerNorm -> ReLU -> Linear), as in the paper.
"""

import torch
import torch.nn as nn


class FeatureTokenizer(nn.Module):
    """(Batch, n_features) -> (Batch, 1 + n_features, d_token), [CLS] first."""

    def __init__(self, n_features: int, d_token: int) -> None:
        super().__init__()
        bound = d_token ** -0.5
        self.weight = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))
        self.cls = nn.Parameter(torch.empty(1, 1, d_token).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        return torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)


class FTTransformer(nn.Module):
    """(Batch, n_features) -> (Batch, 1) logits."""

    def __init__(
        self,
        n_features: int,
        d_token: int = 32,
        n_blocks: int = 2,
        n_heads: int = 4,
        d_ffn: int = 64,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_token % n_heads:
            raise ValueError(f"❌ d_token ({d_token}) must be a multiple of n_heads ({n_heads}).")
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        block = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_ffn, dropout=ffn_dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        block.self_attn.dropout = attention_dropout
        self.blocks = nn.TransformerEncoder(block, num_layers=n_blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.blocks(self.tokenizer(x))
        return self.head(tokens[:, 0])
