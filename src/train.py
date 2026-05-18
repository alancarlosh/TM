from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.config import CFG
from src.data_loader import build_index, make_dataloaders, split_by_patient
from src.metrics import compute_metrics, dice_score, iou_score, reduce_metric_dict
from src.model import UNet
from src.utils import ensure_dirs, plot_training_history, save_df, save_json, set_seed, to_device


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight], dtype=torch.float32)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.pos_weight.device != logits.device:
            self.pos_weight = self.pos_weight.to(logits.device)
            self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-8
        inter = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        soft_dice = ((2.0 * inter + smooth) / (union + smooth)).mean()
        dice = 1.0 - soft_dice
        return self.bce_weight * bce + self.dice_weight * dice


def run_epoch(
    model: UNet,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    metrics_all: list[dict[str, float]] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            logits = model(images)
            loss = criterion(logits, masks)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            running_loss += float(loss.item())
            metrics_all.append(compute_metrics(preds, masks))

    avg_loss = running_loss / max(len(loader), 1)
    avg_metrics = reduce_metric_dict(metrics_all)
    return avg_loss, avg_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for binary tumor segmentation")
    parser.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    parser.add_argument("--split-file", type=Path, default=CFG.split_file)
    parser.add_argument("--epochs", type=int, default=CFG.num_epochs)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--lr", type=float, default=CFG.learning_rate)
    parser.add_argument("--num-workers", type=int, default=CFG.num_workers)
    parser.add_argument("--device", type=str, default=CFG.device)
    parser.add_argument("--pos-weight", type=float, default=8.0)
    parser.add_argument("--features", type=str, default="32,64,128,256")
    parser.add_argument("--augment-train", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(CFG.random_state)

    ensure_dirs([
        CFG.checkpoint_dir,
        CFG.metrics_dir,
        CFG.figures_dir,
        CFG.predictions_dir,
        CFG.split_file.parent,
    ])

    print("[1/5] Building index from .mat files...")
    index_df = build_index(args.data_dir, CFG.image_size)
    save_df(index_df, CFG.processed_dir / "index.csv")

    print("[2/5] Creating/loading patient-level splits...")
    if args.split_file.exists():
        split_df = pd.read_csv(args.split_file)
    else:
        split_df = split_by_patient(
            index_df,
            train_ratio=CFG.train_ratio,
            val_ratio=CFG.val_ratio,
            test_ratio=CFG.test_ratio,
            random_state=CFG.random_state,
        )
        save_df(split_df, args.split_file)

    split_counts = split_df.groupby(["split"]).size().to_dict()
    split_counts_by_label = (
        split_df.groupby(["split", "label_name"]).size().reset_index(name="count")
    )
    save_df(split_counts_by_label, CFG.metrics_dir / "split_counts_by_label.csv")

    print("[3/5] Creating dataloaders...")
    loaders = make_dataloaders(
        split_df,
        image_size=CFG.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment_train=args.augment_train,
    )

    print("[4/5] Training model...")
    device = to_device(args.device)
    features = [int(x.strip()) for x in args.features.split(",") if x.strip()]
    model = UNet(in_channels=1, out_channels=1, features=features).to(device)
    criterion = BCEDiceLoss(CFG.bce_weight, CFG.dice_weight, pos_weight=args.pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
    }

    best_val_dice = -1.0
    best_epoch = -1
    no_improve_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_metrics = run_epoch(model, loaders["val"], criterion, None, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_dice={val_metrics['dice']:.4f} val_iou={val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(model.state_dict(), CFG.model_file)
        else:
            no_improve_epochs += 1

        scheduler.step(val_metrics["dice"])

        if no_improve_epochs >= args.early_stop_patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no val Dice improvement in {args.early_stop_patience} epochs)."
            )
            break

    print("[5/5] Saving training artifacts...")
    plot_training_history(history, CFG.figures_dir / "training_curves.png")

    train_summary = {
        "image_size": CFG.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "loss": "BCEWithLogits + DiceLoss",
        "best_val_dice": best_val_dice,
        "best_epoch": best_epoch,
        "split_counts": split_counts,
    }
    save_json(train_summary, CFG.metrics_dir / "train_summary.json")
    save_json(history, CFG.metrics_dir / "train_history.json")

    # Keep a compact thesis-ready text report scaffold.
    report_lines = [
        "Resumen de entrenamiento",
        f"- Numero de imagenes train/val/test: {split_counts}",
        f"- Resolucion usada: {CFG.image_size}",
        f"- Batch size: {args.batch_size}",
        f"- Epocas entrenadas: {args.epochs}",
        f"- Learning rate: {args.lr}",
        "- Funcion de perdida: BCEWithLogits + DiceLoss",
        "- Optimizador: Adam",
        f"- Mejor Dice de validacion: {best_val_dice:.6f}",
        f"- Mejor epoca: {best_epoch}",
    ]
    (CFG.results_dir / "experiment_summary.txt").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
