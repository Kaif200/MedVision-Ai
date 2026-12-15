"""Image validation, preprocessing (denoise, contrast, resize) and augmentation."""
from __future__ import annotations

import io

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import ALLOWED_EXTENSIONS, IMAGENET_MEAN, IMAGENET_STD, MAX_UPLOAD_BYTES, task_cfg


# ---------------------------------------------------------------- validation
class ImageValidationError(ValueError):
    pass


def validate_upload(data: bytes, filename: str, task: str | None = None) -> tuple[Image.Image, list[str]]:
    """Validate raw upload bytes. Returns (RGB PIL image, non-fatal warnings) or raises."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(f"Unsupported file type '{ext}'. Allowed: JPG, JPEG, PNG.")
    if not data:
        raise ImageValidationError("Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageValidationError(f"File too large (> {MAX_UPLOAD_BYTES // 2**20} MB).")
    try:
        probe = Image.open(io.BytesIO(data))
        fmt = probe.format
        probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as e:  # corrupt / not an image
        raise ImageValidationError(f"File is not a readable image: {e}") from e
    if fmt not in ("JPEG", "PNG"):
        raise ImageValidationError(f"Content is {fmt}, not JPEG/PNG (extension mismatch).")
    img = ImageOps.exif_transpose(img)  # re-encoding later also strips EXIF metadata
    w, h = img.size
    if min(w, h) < 32:
        raise ImageValidationError(f"Image too small ({w}x{h}); minimum side is 32 px.")
    if max(w, h) > 8000:
        raise ImageValidationError(f"Image too large ({w}x{h}).")
    img = img.convert("RGB")
    arr = np.asarray(img)

    warnings: list[str] = []
    if arr.std() < 5:
        raise ImageValidationError("Image is nearly uniform (blank); cannot be analysed.")
    ratio = max(w, h) / min(w, h)
    if ratio > 2.5:
        warnings.append(f"Unusual aspect ratio ({ratio:.1f}:1); the image will be resized and may be distorted.")
    if task is not None:
        cfg = task_cfg(task)
        if cfg.get("grayscale"):
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            if hsv[..., 1].mean() > 40:
                warnings.append("Image is strongly coloured but this task expects a grayscale scan - "
                                "it may be the wrong modality.")
    return img, warnings


# ---------------------------------------------------------------- preprocessing
def preprocess_uint8(img: np.ndarray, task: str, size: int) -> np.ndarray:
    """Deterministic pipeline: resize -> (gray) -> denoise -> CLAHE. uint8 RGB in/out."""
    cfg = task_cfg(task)
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    if img.shape[:2] != (size, size):
        interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
        img = cv2.resize(img, (size, size), interpolation=interp)
    if cfg.get("grayscale"):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if cfg.get("denoise"):
            g = cv2.fastNlMeansDenoising(g, None, h=4, templateWindowSize=3, searchWindowSize=11)
        if cfg.get("clahe"):
            g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
        return np.stack([g] * 3, -1)
    if cfg.get("denoise"):
        img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 3, 11)
    if cfg.get("clahe"):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img


def preprocess_pil(img: Image.Image, task: str, size: int) -> np.ndarray:
    return preprocess_uint8(np.asarray(img.convert("RGB")), task, size)


# ---------------------------------------------------------------- augmentation
def get_transforms(task: str, train: bool):
    """Albumentations pipeline. Augmentations come from the task config (medically appropriate)."""
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if not train:
        return A.Compose(norm)
    a = task_cfg(task)["aug"]
    ops = []
    if a.get("hflip"):
        ops.append(A.HorizontalFlip(p=0.5))
    if a.get("vflip"):
        ops.append(A.VerticalFlip(p=0.5))
    ops.append(A.Affine(rotate=(-a["rotate"], a["rotate"]), scale=(1 - a["scale"], 1 + a["scale"]),
                        translate_percent=(-0.05, 0.05), border_mode=cv2.BORDER_REFLECT_101, p=0.7))
    ops.append(A.RandomBrightnessContrast(a["brightness"], a["brightness"], p=0.5))
    ops.append(A.GaussNoise(std_range=(0.01, 0.04), p=0.2))
    return A.Compose(ops + norm)


def to_tensor_batch(imgs: np.ndarray):
    """uint8 (N,H,W,3) -> normalised float tensor (N,3,H,W)."""
    import torch
    x = torch.from_numpy(np.array(imgs, copy=True)).float().div(255.0).permute(0, 3, 1, 2)
    m = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - m) / s
