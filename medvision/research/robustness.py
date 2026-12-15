"""Robustness testing: image corruptions, adversarial attacks (FGSM / PGD) and OOD-detection AUROC."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ..config import IMAGENET_MEAN, IMAGENET_STD
from ..preprocess import to_tensor_batch

# ------------------------------------------------------------------ corruptions (uint8 RGB in/out)
SEVERITY = {
    "gaussian_noise": [4, 8, 16],          # sigma in grey-levels
    "gaussian_blur": [0.7, 1.2, 2.0],      # sigma px
    "brightness": [20, 40, 70],            # additive shift
    "contrast": [0.8, 0.6, 0.4],           # multiplicative around mean
    "jpeg": [40, 20, 8],                   # quality
}


def corrupt(X: np.ndarray, kind: str, level: int, seed: int = 0) -> np.ndarray:
    p = SEVERITY[kind][level]
    rng = np.random.default_rng(seed)
    out = np.empty_like(X)
    for i, x in enumerate(X):
        if kind == "gaussian_noise":
            y = x.astype(np.float32) + rng.normal(0, p, x.shape)
        elif kind == "gaussian_blur":
            y = cv2.GaussianBlur(x, (0, 0), p).astype(np.float32)
        elif kind == "brightness":
            y = x.astype(np.float32) + p
        elif kind == "contrast":
            m = x.mean()
            y = (x.astype(np.float32) - m) * p + m
        elif kind == "jpeg":
            ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(p)])
            y = cv2.imdecode(buf, 1)[..., ::-1].astype(np.float32)
        else:
            raise ValueError(kind)
        out[i] = np.clip(y, 0, 255).astype(np.uint8)
    return out


@torch.no_grad()
def _acc(model, X, y, T=1.0):
    p = torch.cat([F.softmax(model(to_tensor_batch(X[i:i + 128])) / T, -1) for i in range(0, len(X), 128)])
    return float((p.argmax(1).numpy() == y).mean())


def corruption_report(pred, X: np.ndarray, y: np.ndarray) -> dict:
    res = {"clean": _acc(pred.model, X, y, pred.T)}
    for kind in SEVERITY:
        res[kind] = [_acc(pred.model, corrupt(X, kind, l), y, pred.T) for l in range(3)]
    return res


# ------------------------------------------------------------------ adversarial
def _pixel_model(model):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return lambda x01: model((x01 - mean) / std)


def adversarial_attack(model, X: np.ndarray, y: np.ndarray, eps: float, method: str = "pgd",
                       steps: int = 10, batch: int = 64) -> float:
    """Accuracy under an L-inf attack with budget eps (in [0,1] pixel units, e.g. 2/255)."""
    model.eval()
    f = _pixel_model(model)
    correct = 0
    for i in range(0, len(X), batch):
        x0 = torch.from_numpy(X[i:i + batch]).float().div(255).permute(0, 3, 1, 2)
        yb = torch.from_numpy(y[i:i + batch])
        if eps == 0:
            xa = x0
        else:
            xa = x0.clone()
            n_steps = 1 if method == "fgsm" else steps
            step = eps if method == "fgsm" else 2.5 * eps / steps
            if method == "pgd":
                xa = (xa + torch.empty_like(xa).uniform_(-eps, eps)).clamp(0, 1)
            for _ in range(n_steps):
                xa.requires_grad_(True)
                loss = F.cross_entropy(f(xa), yb)
                g, = torch.autograd.grad(loss, xa)
                xa = xa.detach() + step * g.sign()
                xa = torch.min(torch.max(xa, x0 - eps), x0 + eps).clamp(0, 1)
        with torch.no_grad():
            correct += (f(xa).argmax(1) == yb).sum().item()
    return correct / len(X)


def adversarial_report(pred, X, y, eps_list=(0, 1 / 255, 2 / 255, 4 / 255)) -> dict:
    return {m: {f"{round(e * 255)}/255": adversarial_attack(pred.model, X, y, e, m) for e in eps_list}
            for m in ("fgsm", "pgd")}


# ------------------------------------------------------------------ OOD detection quality
def ood_auroc(pred, X_id: np.ndarray, X_ood: np.ndarray) -> float:
    """AUROC of the Mahalanobis score for separating ID (0) from OOD (1) images (preprocessed uint8)."""
    def feats(X):
        with torch.no_grad():
            m = pred.model
            return torch.cat([m.forward_head(m.forward_features(to_tensor_batch(X[i:i + 128])), pre_logits=True)
                              for i in range(0, len(X), 128)]).numpy()
    s_id, s_ood = pred.ood.score(feats(X_id)), pred.ood.score(feats(X_ood))
    return float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_ood))], np.r_[s_id, s_ood]))


def noise_images(n: int, size: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8)
