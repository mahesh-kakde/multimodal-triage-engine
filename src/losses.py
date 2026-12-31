from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    class_counts: Sequence[int] | np.ndarray,
    mode: str = "effective_num",
    beta: float = 0.999,
) -> torch.Tensor:
    counts = np.asarray(class_counts, dtype=np.float64)
    num_classes = counts.shape[0]
    if num_classes == 0:
        raise ValueError("class_counts must be non-empty")

    if mode == "none":
        return torch.ones(num_classes, dtype=torch.float32)

    raw = np.zeros(num_classes, dtype=np.float64)
    positive = counts > 0
    if mode == "effective_num":
        if not (0.0 < beta < 1.0):
            raise ValueError(f"effective_beta must be in (0, 1), got {beta}")
        raw[positive] = (1.0 - beta) / (1.0 - np.power(beta, counts[positive]))
    elif mode == "inv_sqrt":
        raw[positive] = np.power(counts[positive], -0.5)
    else:
        raise ValueError(f"unsupported alpha_mode: {mode}")

    total = raw.sum()
    if total <= 0.0:
        raise ValueError("class_counts must contain at least one positive count")

    # normalize weights to sum to num_classes to preserve loss scale across folds
    normalized = raw * (num_classes / total)
    return torch.tensor(normalized, dtype=torch.float32)


def compute_pos_weight(y_mal: Sequence[int] | np.ndarray) -> float:
    arr = np.asarray(y_mal, dtype=np.int64)
    n_pos = int((arr == 1).sum())
    n_neg = int((arr == 0).sum())
    if n_pos == 0:
        raise ValueError("cannot compute pos_weight with zero positive samples")
    return float(n_neg / n_pos)


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | Sequence[float] | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"invalid reduction: {reduction}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction
        if alpha is not None:
            alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha_tensor)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # compute in float32 for numerical stability under fp16 autocast
        log_probs = F.log_softmax(logits.float(), dim=-1)
        targets = targets.long()
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()

        if self.label_smoothing > 0.0:
            smooth_nll = -log_probs.mean(dim=-1)
            base_loss = (1.0 - self.label_smoothing) * (-log_pt) + self.label_smoothing * smooth_nll
        else:
            base_loss = -log_pt

        if self.gamma > 0.0:
            modulating = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
            loss = modulating * base_loss
        else:
            loss = base_loss

        if self.alpha is not None:
            loss = self.alpha.gather(0, targets) * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        diag_loss_fn: nn.Module,
        aux_weight: float = 0.4,
        pos_weight: float | torch.Tensor | None = None,
        use_aux_head: bool = True,
    ) -> None:
        super().__init__()
        self.diag_loss_fn = diag_loss_fn
        self.aux_weight = float(aux_weight)
        self.use_aux_head = bool(use_aux_head)
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=torch.float32).reshape(1)
            self.register_buffer("pos_weight", pw)
        else:
            self.pos_weight = None

    def forward(
        self,
        diag_logits: torch.Tensor,
        y_diag: torch.Tensor,
        mal_logit: torch.Tensor | None = None,
        y_mal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss_diag = self.diag_loss_fn(diag_logits, y_diag)
        if self.use_aux_head and self.aux_weight > 0.0 and mal_logit is not None and y_mal is not None:
            loss_mal = F.binary_cross_entropy_with_logits(
                mal_logit.float().view(-1),
                y_mal.float().view(-1),
                pos_weight=self.pos_weight,
            )
            loss_total = loss_diag + self.aux_weight * loss_mal
        else:
            loss_mal = loss_diag.new_zeros(())
            loss_total = loss_diag

        return loss_total, {
            "loss_total": loss_total.detach(),
            "loss_diag": loss_diag.detach(),
            "loss_mal": loss_mal.detach(),
        }


def build_loss(
    loss_cfg: dict[str, Any],
    train_class_counts: Sequence[int] | np.ndarray,
    train_y_mal: Sequence[int] | np.ndarray | None = None,
    use_aux_head: bool = True,
) -> MultiTaskLoss:
    name = loss_cfg.get("name", "focal")
    alpha_mode = loss_cfg.get("alpha_mode", "effective_num")
    beta = float(loss_cfg.get("effective_beta", 0.999))
    gamma = float(loss_cfg.get("gamma", 2.0))
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    aux_weight = float(loss_cfg.get("aux_weight", 0.4))

    if name == "ce":
        diag_loss = FocalLoss(gamma=0.0, alpha=None, label_smoothing=label_smoothing)
    elif name == "weighted_ce":
        weights = compute_class_weights(train_class_counts, mode=alpha_mode, beta=beta)
        diag_loss = FocalLoss(gamma=0.0, alpha=weights, label_smoothing=label_smoothing)
    elif name == "focal":
        weights = compute_class_weights(train_class_counts, mode=alpha_mode, beta=beta)
        diag_loss = FocalLoss(gamma=gamma, alpha=weights, label_smoothing=label_smoothing)
    else:
        raise ValueError(f"unsupported loss name: {name}")

    pos_weight = None
    if use_aux_head and aux_weight > 0.0 and train_y_mal is not None:
        pos_weight = compute_pos_weight(train_y_mal)

    return MultiTaskLoss(
        diag_loss_fn=diag_loss,
        aux_weight=aux_weight,
        pos_weight=pos_weight,
        use_aux_head=use_aux_head,
    )