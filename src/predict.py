from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.config import CFG
from src.data_loader import make_dataloaders
from src.model import UNet
from src.utils import save_prediction_figure, to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate test prediction figures")
    parser.add_argument("--split-file", type=Path, default=CFG.split_file)
    parser.add_argument("--model-file", type=Path, default=CFG.model_file)
    parser.add_argument("--num-examples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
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

    saved = 0
    with torch.no_grad():
        for batch in tqdm(loaders["test"], desc="Predicting"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            source_files = batch["source_file"]

            logits = model(images)
            preds = (torch.sigmoid(logits) > args.threshold).float()

            for i in range(images.shape[0]):
                image_np = images[i, 0].cpu().numpy()
                gt_np = masks[i, 0].cpu().numpy()
                pr_np = preds[i, 0].cpu().numpy()

                out_name = f"{Path(source_files[i]).stem}_pred.png"
                out_path = CFG.predictions_dir / out_name
                save_prediction_figure(image_np, gt_np, pr_np, out_path)

                saved += 1
                if saved >= args.num_examples:
                    print(f"Saved {saved} prediction figures to {CFG.predictions_dir}")
                    return

    print(f"Saved {saved} prediction figures to {CFG.predictions_dir}")


if __name__ == "__main__":
    main()
