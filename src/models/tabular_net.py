from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn


def embedding_dim_for_cardinality(cardinality: int) -> int:
    if cardinality < 2:
        raise ValueError(f"categorical cardinality must be >= 2, got {cardinality}")
    return min(16, max(2, int(math.ceil(math.sqrt(cardinality)))))


class EntityEmbeddingEncoder(nn.Module):
    def __init__(self, cat_cardinalities: Sequence[int], num_features_dim: int = 6) -> None:
        super().__init__()
        self.cat_cardinalities = [int(c) for c in cat_cardinalities]
        self.num_features_dim = int(num_features_dim)

        emb_dims = [embedding_dim_for_cardinality(c) for c in self.cat_cardinalities]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, dim) for card, dim in zip(self.cat_cardinalities, emb_dims)]
        )
        self.num_norm = nn.LayerNorm(self.num_features_dim)
        self.out_dim = sum(emb_dims) + self.num_features_dim

    def forward(self, cat_features: torch.Tensor, num_features: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat_features[:, i]) for i, emb in enumerate(self.embeddings)]
        parts.append(self.num_norm(num_features))
        return torch.cat(parts, dim=-1)


class ResidualTabularBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + self.drop(h)


class TabularNet(nn.Module):
    def __init__(
        self,
        cat_cardinalities: Sequence[int],
        num_features_dim: int = 6,
        embed_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = EntityEmbeddingEncoder(cat_cardinalities, num_features_dim=num_features_dim)
        self.in_proj = nn.Linear(self.encoder.out_dim, embed_dim)
        self.in_norm = nn.LayerNorm(embed_dim)
        self.in_act = nn.GELU()
        self.in_drop = nn.Dropout(dropout)
        self.res_block = ResidualTabularBlock(embed_dim, dropout=dropout)

    def forward(self, cat_features: torch.Tensor, num_features: torch.Tensor) -> torch.Tensor:
        raw = self.encoder(cat_features, num_features)
        h = self.in_drop(self.in_act(self.in_norm(self.in_proj(raw))))
        return self.res_block(h)