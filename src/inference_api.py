from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.config import CFG
from src.model import UNet
from src.utils import to_device

app = FastAPI(title="Brain Tumor Segmentation API", version="1.0.0")

DEVICE = to_device(CFG.device)
MODEL = UNet(in_channels=1, out_channels=1).to(DEVICE)


@app.on_event("startup")
def load_model() -> None:
    if not Path(CFG.model_file).exists():
        raise RuntimeError(f"Model file not found: {CFG.model_file}")
    MODEL.load_state_dict(torch.load(CFG.model_file, map_location=DEVICE))
    MODEL.eval()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/segment")
async def segment(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.content_type or "image" not in file.content_type:
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    data = await file.read()
    image = Image.open(io.BytesIO(data)).convert("L")
    image_np = np.array(image).astype(np.float32)
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)

    h, w = CFG.image_size
    resized = cv2.resize(image_np, (w, h), interpolation=cv2.INTER_LINEAR)

    input_t = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        logits = MODEL(input_t)
        pred = (torch.sigmoid(logits) > 0.5).float()[0, 0].cpu().numpy().astype(np.uint8)

    tumor_pixels = int(pred.sum())
    tumor_ratio = float(tumor_pixels / pred.size)

    return {
        "image_size": list(CFG.image_size),
        "tumor_pixels": tumor_pixels,
        "tumor_ratio": tumor_ratio,
        "mask": pred.tolist(),
    }
