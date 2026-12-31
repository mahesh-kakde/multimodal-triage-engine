from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import SpatialVisionBranch
from src.models.tabular_net import TabularNet

SUPPORTED_FUSION_MODES = ("image_only", "tabular_only", "concat", "cross_attn")


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int = 256, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # explicit q/k/v projections avoid sdpa export issues on onnx opset 17
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        tokens: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = query.shape[0]
        n_tokens = tokens.shape[1]

        q_in = query.unsqueeze(1)
        q = self.q_proj(q_in).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).view(batch_size, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).view(batch_size, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_drop(attn_weights)
        ctx = torch.matmul(attn_dropped, v)
        ctx = ctx.transpose(1, 2).contiguous().view(batch_size, 1, self.embed_dim)
        out = self.norm(q_in + self.out_proj(ctx)).squeeze(1)
        if return_attn:
            return out, attn_weights
        return out, None


class MultimodalTriageNet(nn.Module):
    def __init__(
        self,
        cat_cardinalities: Sequence[int],
        num_features_dim: int = 6,
        num_classes: int = 6,
        backbone: str | None = "convnext_tiny",
        fusion_mode: str = "cross_attn",
        embed_dim: int = 256,
        attn_heads: int = 8,
        dropout: float = 0.2,
        attn_dropout: float = 0.1,
        use_aux_head: bool = True,
        pretrained: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if fusion_mode not in SUPPORTED_FUSION_MODES:
            raise ValueError(f"unsupported fusion_mode: {fusion_mode!r}; expected {SUPPORTED_FUSION_MODES}")

        self.fusion_mode = fusion_mode
        self.backbone_name = None if (backbone is None or str(backbone).lower() == "none") else str(backbone)
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.use_aux_head = bool(use_aux_head)

        if fusion_mode != "tabular_only":
            if self.backbone_name is None:
                raise ValueError(f"fusion_mode={fusion_mode!r} requires a valid vision backbone")
            self.vision: SpatialVisionBranch | None = SpatialVisionBranch(
                backbone=self.backbone_name,
                embed_dim=self.embed_dim,
                pretrained=pretrained,
                image_size=image_size,
            )
        else:
            self.vision = None

        if fusion_mode != "image_only":
            self.tabular: TabularNet | None = TabularNet(
                cat_cardinalities=cat_cardinalities,
                num_features_dim=num_features_dim,
                embed_dim=self.embed_dim,
                dropout=dropout,
            )
        else:
            self.tabular = None

        if fusion_mode == "cross_attn":
            self.cross_attn: CrossAttentionFusion | None = CrossAttentionFusion(
                embed_dim=self.embed_dim,
                num_heads=attn_heads,
                dropout=attn_dropout,
            )
            neck_in = self.embed_dim * 3
        elif fusion_mode == "concat":
            self.cross_attn = None
            neck_in = self.embed_dim * 2
        else:
            self.cross_attn = None
            neck_in = self.embed_dim

        self.neck = nn.Sequential(
            nn.LayerNorm(neck_in),
            nn.Dropout(dropout),
            nn.Linear(neck_in, self.embed_dim),
            nn.GELU(),
        )
        self.diag_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, self.num_classes),
        )
        self.mal_head: nn.Module | None = (
            nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.embed_dim, 1),
            )
            if self.use_aux_head
            else None
        )

    def forward(
        self,
        image: torch.Tensor,
        cat_features: torch.Tensor,
        num_features: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        attn_weights: torch.Tensor | None = None

        if self.fusion_mode == "image_only":
            assert self.vision is not None
            _, v_pool = self.vision(image)
            fused = v_pool
        elif self.fusion_mode == "tabular_only":
            assert self.tabular is not None
            t = self.tabular(cat_features, num_features)
            fused = t
        elif self.fusion_mode == "concat":
            assert self.vision is not None and self.tabular is not None
            _, v_pool = self.vision(image)
            t = self.tabular(cat_features, num_features)
            fused = torch.cat([v_pool, t], dim=-1)
        else:
            assert self.vision is not None and self.tabular is not None and self.cross_attn is not None
            tokens, v_pool = self.vision(image)
            t = self.tabular(cat_features, num_features)
            v_ctx, attn_weights = self.cross_attn(t, tokens, return_attn=return_attn)
            fused = torch.cat([v_pool, v_ctx, t], dim=-1)

        hidden = self.neck(fused)
        diag_logits = self.diag_head(hidden)
        mal_logit = self.mal_head(hidden) if self.mal_head is not None else None

        if return_attn:
            return diag_logits, mal_logit, attn_weights
        return diag_logits, mal_logit

    def parameter_groups(
        self,
        lr_backbone: float = 1e-4,
        lr_head: float = 3e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        backbone_params: list[nn.Parameter] = []
        backbone_ids: set[int] = set()
        if self.vision is not None:
            for p in self.vision.backbone.parameters():
                if p.requires_grad:
                    backbone_params.append(p)
                    backbone_ids.add(id(p))

        head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})
        if head_params:
            groups.append({"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)})
        return groups


def build_model(
    cfg: dict[str, Any],
    cat_cardinalities: Sequence[int],
    num_features_dim: int = 6,
    num_classes: int = 6,
    pretrained: bool = True,
) -> MultimodalTriageNet:
    model_cfg = cfg["model"]
    data_cfg = cfg.get("data", {})
    return MultimodalTriageNet(
        cat_cardinalities=cat_cardinalities,
        num_features_dim=num_features_dim,
        num_classes=num_classes,
        backbone=model_cfg.get("backbone", "convnext_tiny"),
        fusion_mode=model_cfg.get("fusion_mode", "cross_attn"),
        embed_dim=int(model_cfg.get("embed_dim", 256)),
        attn_heads=int(model_cfg.get("attn_heads", 8)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.1)),
        use_aux_head=bool(model_cfg.get("use_aux_head", True)),
        pretrained=pretrained,
        image_size=int(data_cfg.get("image_size", 224)),
    )