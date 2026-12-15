"""Lung-region cropping for chest X-rays with the open-source torchxrayvision ChestX-Det PSPNet
(Cohen et al., MIT-licensed code; weights downloaded on first use). Crops to the bounding box of the segmented
lungs (+margin) so that borders, laterality markers and burnt-in text outside the lungs cannot drive the prediction.
Falls back to the full image when no lung is found."""
from __future__ import annotations

import cv2
import numpy as np
import torch

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import torchxrayvision as xrv
        _MODEL = xrv.baseline_models.chestx_det.PSPNet().eval()
    return _MODEL


@torch.no_grad()
def lung_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean lung mask (H, W) for an RGB/gray uint8 image."""
    g = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    x = cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = torch.from_numpy((x / 255.0 * 2048 - 1024)[None, None])
    m = _model()
    out = torch.sigmoid(m(x))[0]  # (14, 512, 512)
    idx = [m.targets.index("Left Lung"), m.targets.index("Right Lung")]
    mask = (out[idx] > 0.5).any(0).numpy().astype(np.uint8)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def lung_crop(rgb: np.ndarray, margin: float = 0.06, min_frac: float = 0.05) -> tuple[np.ndarray, bool]:
    """Return (cropped square-ish image, found) - full image and found=False if segmentation fails."""
    mask = lung_mask(rgb)
    h, w = mask.shape
    if mask.mean() < min_frac:
        return rgb, False
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    return rgb[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)], True
