from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from src.utils import TUMOR_LABEL_MAP


@dataclass
class Sample:
    image: np.ndarray
    mask: np.ndarray
    label: int
    label_name: str
    patient_id: str
    source_file: str


def _pick_first_available(d: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in d:
            return d[key]
    return None


def _to_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            return arr[..., 0]
        if arr.shape[0] == 1:
            return arr[0]
        return arr[..., 0]
    raise ValueError(f"Unsupported array shape: {arr.shape}")


def read_mat_file(path: Path) -> Sample:
    try:
        mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        return _read_legacy_mat(path, mat)
    except NotImplementedError:
        return _read_hdf5_mat(path)


def _read_legacy_mat(path: Path, mat: dict[str, Any]) -> Sample:

    image = _pick_first_available(mat, ["image", "cjdata", "img"])
    label = _pick_first_available(mat, ["label", "tumorLabel"])
    patient_id = _pick_first_available(mat, ["PID", "patient_id", "patientID"])
    mask = _pick_first_available(mat, ["tumorMask", "mask"])

    if image is None and "cjdata" in mat:
        cj = mat["cjdata"]
        image = getattr(cj, "image", None)
        label = getattr(cj, "label", label)
        patient_id = getattr(cj, "PID", patient_id)
        mask = getattr(cj, "tumorMask", mask)

    if image is None or label is None or patient_id is None or mask is None:
        raise ValueError(f"Missing required fields in {path}")

    image_2d = _to_2d(image).astype(np.float32)
    mask_2d = (_to_2d(mask) > 0).astype(np.float32)

    label_int = int(np.asarray(label).item())
    patient = str(np.asarray(patient_id).item())

    return Sample(
        image=image_2d,
        mask=mask_2d,
        label=label_int,
        label_name=TUMOR_LABEL_MAP.get(label_int, f"unknown_{label_int}"),
        patient_id=patient,
        source_file=path.name,
    )


def _read_hdf5_mat(path: Path) -> Sample:
    with h5py.File(path, "r") as f:
        if "cjdata" not in f:
            raise ValueError(f"Missing cjdata group in {path}")
        cj = f["cjdata"]

        image = np.array(cj["image"])
        mask = np.array(cj["tumorMask"])
        label_arr = np.array(cj["label"])
        pid_arr = np.array(cj["PID"])

    image_2d = _to_2d(image).astype(np.float32)
    mask_2d = (_to_2d(mask) > 0).astype(np.float32)

    label_int = int(np.asarray(label_arr).squeeze().item())
    # PID comes as uint16 char codes in this dataset format.
    patient = "".join(chr(int(x)) for x in np.asarray(pid_arr).flatten() if int(x) != 0)
    patient = patient or "UNKNOWN_PID"

    return Sample(
        image=image_2d,
        mask=mask_2d,
        label=label_int,
        label_name=TUMOR_LABEL_MAP.get(label_int, f"unknown_{label_int}"),
        patient_id=patient,
        source_file=path.name,
    )


def preprocess_sample(sample: Sample, image_size: tuple[int, int]) -> Sample:
    h, w = image_size

    image = sample.image
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)

    mask = cv2.resize(sample.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.float32)

    return Sample(
        image=image,
        mask=mask,
        label=sample.label,
        label_name=sample.label_name,
        patient_id=sample.patient_id,
        source_file=sample.source_file,
    )


def build_index(data_dir: Path, image_size: tuple[int, int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for mat_file in sorted(data_dir.rglob("*.mat")):
        try:
            sample = preprocess_sample(read_mat_file(mat_file), image_size)
            rows.append(
                {
                    "source_file": sample.source_file,
                    "path": str(mat_file),
                    "patient_id": sample.patient_id,
                    "label": sample.label,
                    "label_name": sample.label_name,
                    "height": sample.image.shape[0],
                    "width": sample.image.shape[1],
                }
            )
        except Exception as err:
            rows.append(
                {
                    "source_file": mat_file.name,
                    "path": str(mat_file),
                    "patient_id": "ERROR",
                    "label": -1,
                    "label_name": "ERROR",
                    "height": -1,
                    "width": -1,
                    "error": str(err),
                }
            )

    df = pd.DataFrame(rows)
    return df


def split_by_patient(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
) -> pd.DataFrame:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Train/val/test ratios must sum to 1.0")

    valid_df = df[df["label"] > 0].copy()

    gss_1 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=random_state)
    train_idx, temp_idx = next(
        gss_1.split(valid_df, groups=valid_df["patient_id"])
    )

    train_df = valid_df.iloc[train_idx].copy()
    temp_df = valid_df.iloc[temp_idx].copy()

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    gss_2 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_fraction_of_temp), random_state=random_state)
    val_idx, test_idx = next(
        gss_2.split(temp_df, groups=temp_df["patient_id"])
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return out


class MatTumorDataset(Dataset):
    def __init__(self, split_df: pd.DataFrame, image_size: tuple[int, int], augment: bool = False):
        self.df = split_df.reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        sample = preprocess_sample(read_mat_file(Path(row["path"])), self.image_size)
        if self.augment:
            sample = self._augment(sample)

        image_t = torch.from_numpy(sample.image).unsqueeze(0).float()
        mask_t = torch.from_numpy(sample.mask).unsqueeze(0).float()

        return {
            "image": image_t,
            "mask": mask_t,
            "label": sample.label,
            "label_name": sample.label_name,
            "patient_id": sample.patient_id,
            "source_file": sample.source_file,
        }

    @staticmethod
    def _augment(sample: Sample) -> Sample:
        image = sample.image.copy()
        mask = sample.mask.copy()

        if np.random.rand() < 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)
        if np.random.rand() < 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)
        return Sample(
            image=image.astype(np.float32),
            mask=(mask > 0.5).astype(np.float32),
            label=sample.label,
            label_name=sample.label_name,
            patient_id=sample.patient_id,
            source_file=sample.source_file,
        )


def make_dataloaders(
    split_df: pd.DataFrame,
    image_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    augment_train: bool = False,
) -> dict[str, DataLoader]:
    loaders: dict[str, DataLoader] = {}
    for split in ["train", "val", "test"]:
        ds = MatTumorDataset(
            split_df[split_df["split"] == split],
            image_size=image_size,
            augment=(augment_train and split == "train"),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
    return loaders
