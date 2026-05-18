from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    split_file: Path = Path("data/splits/splits.csv")

    image_size: tuple[int, int] = (256, 256)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42

    batch_size: int = 8
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 2
    device: str = "cuda"

    bce_weight: float = 0.5
    dice_weight: float = 0.5

    checkpoint_dir: Path = Path("checkpoints")
    results_dir: Path = Path("results")
    metrics_dir: Path = Path("results/metrics")
    figures_dir: Path = Path("results/figures")
    predictions_dir: Path = Path("results/predictions")

    model_file: Path = Path("checkpoints/unet_best.pt")


CFG = Config()
