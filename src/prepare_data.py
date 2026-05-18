from __future__ import annotations

import argparse
from pathlib import Path

from src.config import CFG
from src.data_loader import build_index, split_by_patient
from src.utils import ensure_dirs, save_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare index and patient-level splits")
    parser.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs([CFG.processed_dir, CFG.split_file.parent, CFG.metrics_dir])

    index_df = build_index(args.data_dir, CFG.image_size)
    save_df(index_df, CFG.processed_dir / "index.csv")

    split_df = split_by_patient(
        index_df,
        train_ratio=CFG.train_ratio,
        val_ratio=CFG.val_ratio,
        test_ratio=CFG.test_ratio,
        random_state=CFG.random_state,
    )
    save_df(split_df, CFG.split_file)

    split_counts = split_df.groupby(["split"]).size().reset_index(name="count")
    split_counts_by_label = (
        split_df.groupby(["split", "label_name"]).size().reset_index(name="count")
    )

    save_df(split_counts, CFG.metrics_dir / "split_counts.csv")
    save_df(split_counts_by_label, CFG.metrics_dir / "split_counts_by_label.csv")

    print("Data prepared successfully.")
    print(split_counts)


if __name__ == "__main__":
    main()
