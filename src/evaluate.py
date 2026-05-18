from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.config import CFG
from src.data_loader import make_dataloaders
from src.metrics import compute_metrics, reduce_metric_dict
from src.model import UNet
from src.utils import save_df, save_json, to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate U-Net segmentation model")
    parser.add_argument("--split-file", type=Path, default=CFG.split_file)
    parser.add_argument("--model-file", type=Path, default=CFG.model_file)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--num-workers", type=int, default=CFG.num_workers)
    parser.add_argument("--device", type=str, default=CFG.device)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--features", type=str, default="32,64,128,256")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split_df = pd.read_csv(args.split_file)
    loaders = make_dataloaders(
        split_df,
        image_size=CFG.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    device = to_device(args.device)
    features = [int(x.strip()) for x in args.features.split(",") if x.strip()]
    model = UNet(in_channels=1, out_channels=1, features=features).to(device)
    model.load_state_dict(torch.load(args.model_file, map_location=device))
    model.eval()

    global_metrics: list[dict[str, float]] = []
    metrics_by_tumor: dict[str, list[dict[str, float]]] = defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(loaders["test"], desc="Evaluating"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            labels = batch["label_name"]

            logits = model(images)
            preds = (torch.sigmoid(logits) > args.threshold).float()

            # batch-level global
            b_metrics = compute_metrics(preds, masks)
            global_metrics.append(b_metrics)

            # sample-level by tumor type
            for i in range(images.shape[0]):
                sample_metrics = compute_metrics(preds[i : i + 1], masks[i : i + 1])
                metrics_by_tumor[labels[i]].append(sample_metrics)

    global_result = reduce_metric_dict(global_metrics)
    by_tumor_rows = []

    for tumor_type, values in metrics_by_tumor.items():
        reduced = reduce_metric_dict(values)
        reduced["tumor_type"] = tumor_type
        reduced["num_samples"] = len(values)
        by_tumor_rows.append(reduced)

    by_tumor_df = pd.DataFrame(by_tumor_rows).sort_values("tumor_type")

    save_json(global_result, CFG.metrics_dir / "global_metrics.json")
    save_df(by_tumor_df, CFG.metrics_dir / "metrics_by_tumor.csv")

    print("Global metrics:")
    for k, v in global_result.items():
        print(f"- {k}: {v:.6f}")


if __name__ == "__main__":
    main()
