from __future__ import annotations

import numpy as np
import torch


def dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2.0 * intersection + eps) / (union + eps)).mean()


def iou_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return ((intersection + eps) / (union + eps)).mean()


def precision_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    tp = (pred * target).sum(dim=(1, 2, 3))
    fp = (pred * (1 - target)).sum(dim=(1, 2, 3))
    return ((tp + eps) / (tp + fp + eps)).mean()


def recall_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    tp = (pred * target).sum(dim=(1, 2, 3))
    fn = ((1 - pred) * target).sum(dim=(1, 2, 3))
    return ((tp + eps) / (tp + fn + eps)).mean()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    correct = (pred == target).float().sum(dim=(1, 2, 3))
    total = torch.tensor(target[0].numel(), device=target.device, dtype=torch.float32)
    return (correct / total).mean()


def compute_metrics(pred_bin: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    return {
        "dice": float(dice_score(pred_bin, target).item()),
        "iou": float(iou_score(pred_bin, target).item()),
        "precision": float(precision_score(pred_bin, target).item()),
        "recall": float(recall_score(pred_bin, target).item()),
        "pixel_accuracy": float(pixel_accuracy(pred_bin, target).item()),
    }


def reduce_metric_dict(metric_list: list[dict[str, float]]) -> dict[str, float]:
    if not metric_list:
        return {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "pixel_accuracy": 0.0}

    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}
