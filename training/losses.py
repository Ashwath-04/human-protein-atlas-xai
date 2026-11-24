"""Multi-label losses: BCE, positive-weighted BCE and focal loss."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Sigmoid focal loss (Lin et al. 2017), mean over elements."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        loss = (1 - p_t) ** self.gamma * bce
        if self.alpha is not None:
            loss = loss * (self.alpha * targets + (1 - self.alpha) * (1 - targets))
        return loss.mean()


def pos_weights(y_train: np.ndarray, cap: float = 10.0) -> torch.Tensor:
    """neg/pos ratio per class, square-rooted and capped to avoid exploding rare classes."""
    pos = y_train.sum(0)
    neg = len(y_train) - pos
    w = np.sqrt(neg / np.maximum(pos, 1))
    return torch.tensor(np.clip(w, 1.0, cap), dtype=torch.float32)


def build_loss(name: str, y_train: np.ndarray | None = None, gamma: float = 2.0, cap: float = 10.0) -> nn.Module:
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        if y_train is None:
            raise ValueError("weighted_bce needs training labels")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weights(y_train, cap))
    if name == "focal":
        return FocalLoss(gamma=gamma)
    raise ValueError(f"unknown loss {name!r}")
