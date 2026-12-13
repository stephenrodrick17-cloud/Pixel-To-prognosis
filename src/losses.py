"""Phase 5 - Loss functions for imbalanced 3D multiclass segmentation.

The enhancing-tumour class (label 3) is tiny and receives the highest competition
weight, so the default criterion is a Dice + Cross-Entropy combination with
per-class CE weights that up-weight ET.

All losses take raw logits of shape (B, C, D, H, W) and integer targets
(B, D, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                   include_background: bool = False, eps: float = 1e-5) -> torch.Tensor:
    """Per-class soft Dice loss, averaged over classes present in the batch."""
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target.long(), num_classes).permute(0, 4, 1, 2, 3).float()

    dims = (0, 2, 3, 4)
    inter = (probs * target_1h).sum(dims)
    denom = probs.sum(dims) + target_1h.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)

    start = 0 if include_background else 1
    dice = dice[start:]
    # only average over classes that actually appear in this batch
    present = target_1h[:, start:].sum(dims) > 0
    if present.any():
        dice = dice[present]
    return 1.0 - dice.mean()


def generalized_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                          eps: float = 1e-5) -> torch.Tensor:
    """Generalized Dice (Crum) - weights classes inversely by volume."""
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target.long(), num_classes).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    ref = target_1h.sum(dims)
    w = 1.0 / (ref ** 2 + eps)
    inter = (probs * target_1h).sum(dims)
    dice = (2 * inter + eps) / (probs.sum(dims) + ref + eps)
    return 1.0 - (w * dice).sum() / (w.sum() + eps)


class DiceCELoss(nn.Module):
    """Combined Dice + weighted Cross-Entropy (default criterion)."""

    def __init__(self, dice_weight: float = 1.0, ce_weight: float = 1.0,
                 class_weights=None, dice_include_background: bool = False,
                 label_smoothing: float = 0.0, use_generalized: bool = False):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.include_bg = dice_include_background
        self.use_generalized = use_generalized
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.use_generalized:
            d = generalized_dice_loss(logits, target)
        else:
            d = soft_dice_loss(logits, target, include_background=self.include_bg)
        ce = self.ce(logits, target.long())
        return self.dice_weight * d + self.ce_weight * ce


class FocalLoss(nn.Module):
    """Multiclass focal loss (available for ablation, off by default)."""

    def __init__(self, gamma: float = 2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target.long().unsqueeze(1)).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.class_weights is not None:
            loss = loss * self.class_weights[target.long()]
        return loss.mean()


def build_loss(cfg: dict) -> nn.Module:
    lc = cfg["training"]["loss"]
    name = lc.get("name", "dice_ce")
    if name == "dice_ce":
        return DiceCELoss(
            dice_weight=lc.get("dice_weight", 1.0),
            ce_weight=lc.get("ce_weight", 1.0),
            class_weights=lc.get("class_weights"),
            dice_include_background=lc.get("dice_include_background", False),
            label_smoothing=cfg["training"].get("label_smoothing", 0.0),
            use_generalized=lc.get("use_generalized", False),
        )
    if name == "focal":
        return FocalLoss(gamma=lc.get("gamma", 2.0), class_weights=lc.get("class_weights"))
    raise ValueError(f"Unknown loss: {name}")
