from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("convnext_tiny", "efficientnet_b0", "vit_b_16")


class SpatialVisionBranch(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_tiny",
        embed_dim: int = 256,
        pretrained: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"unsupported backbone: {backbone!r}; expected one of {SUPPORTED_BACKBONES}")
        if image_size != 224:
            raise ValueError(f"fixed 224x224 spatial grid required for pretrained token geometry, got {image_size}")

        self.backbone_name = backbone
        self.embed_dim = int(embed_dim)

        if backbone == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.convnext_tiny(weights=weights).features
            self.feat_dim = 768
            self.grid_size = (7, 7)
            self.num_tokens = 49
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights).features
            self.feat_dim = 1280
            self.grid_size = (7, 7)
            self.num_tokens = 49
        else:
            weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            vit = models.vit_b_16(weights=weights)
            # drop unused imagenet classification head
            vit.heads = nn.Identity()
            self.backbone = vit
            self.feat_dim = 768
            self.grid_size = (14, 14)
            self.num_tokens = 196

        self.norm = nn.LayerNorm(self.feat_dim)
        self.proj = nn.Linear(self.feat_dim, self.embed_dim)
        self.pos_embed = nn.Parameter(torch.empty(1, self.num_tokens, self.embed_dim))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def _extract_raw_tokens(self, image: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "vit_b_16":
            # torchvision vit lacks .features; slice off prepended cls token
            vit = self.backbone
            x = vit._process_input(image)
            batch_size = x.shape[0]
            cls_tok = vit.class_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_tok, x], dim=1)
            x = vit.encoder(x)
            return x[:, 1:, :]

        feat_map = self.backbone(image)
        return feat_map.flatten(2).transpose(1, 2)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_tokens = self._extract_raw_tokens(image)
        tokens = self.proj(self.norm(raw_tokens)) + self.pos_embed
        v_pool = tokens.mean(dim=1)
        return tokens, v_pool