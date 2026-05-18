from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


TUMOR_LABEL_MAP = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary",
}


def ensure_dirs(paths: list[Path]) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_csv(path.with_suffix(".csv"), index=False)


def plot_training_history(history: dict[str, list[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.get("train_loss", []), label="train_loss")
    plt.plot(history.get("val_loss", []), label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.25)

    plt.subplot(1, 2, 2)
    plt.plot(history.get("val_dice", []), label="val_dice")
    plt.plot(history.get("val_iou", []), label="val_iou")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    img = image.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    rgb = np.stack([img, img, img], axis=-1)

    red = np.zeros_like(rgb)
    red[..., 0] = 1.0
    mask_bool = mask > 0.5

    rgb[mask_bool] = (1.0 - alpha) * rgb[mask_bool] + alpha * red[mask_bool]
    return (rgb * 255).astype(np.uint8)


def save_prediction_figure(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = image.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img_u8 = (img * 255).astype(np.uint8)

    gt_u8 = ((gt_mask > 0.5).astype(np.uint8) * 255)
    pred_u8 = ((pred_mask > 0.5).astype(np.uint8) * 255)
    err_u8 = (np.abs(gt_u8.astype(np.int16) - pred_u8.astype(np.int16))).astype(np.uint8)

    orig_rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)
    gt_rgb = np.stack([gt_u8, gt_u8, gt_u8], axis=-1)
    pred_rgb = np.stack([pred_u8, pred_u8, pred_u8], axis=-1)
    overlay_rgb = overlay_mask(image, pred_mask)
    err_rgb = np.stack([err_u8, np.zeros_like(err_u8), np.zeros_like(err_u8)], axis=-1)

    panel = np.concatenate([orig_rgb, gt_rgb, pred_rgb, overlay_rgb, err_rgb], axis=1)

    import cv2  # local import to keep dependency localized

    cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
