"""Inference engine: loads a trained checkpoint and produces calibrated predictions with uncertainty,
OOD detection and (optionally) explanations."""
from __future__ import annotations

import json
import threading

import cv2
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import LOW_CONFIDENCE_THRESHOLD, MODEL_NAMES, RUNS_DIR, run_dir, task_cfg
from .models import build_model, target_layer
from .preprocess import preprocess_pil, to_tensor_batch
from .uncertainty import (MahalanobisOOD, energy_score, entropy, mc_dropout_predict, uncertainty_warnings)


def available_models(task: str) -> list[str]:
    names = list(MODEL_NAMES)
    base = run_dir(task, "x").parent
    if base.exists():  # adversarially fine-tuned variants of any architecture: <arch>_adv
        names += [d.name for d in sorted(base.iterdir()) if d.name.endswith("_adv") and d.name not in names]
    return [m for m in names if (run_dir(task, m) / "best.pt").exists()]


def available_tasks() -> list[str]:
    from .config import TASKS
    return [t for t in TASKS if available_models(t)]


class Predictor:
    def __init__(self, task: str, model_name: str, runs_dir: Path | None = None):
        d = (runs_dir / task / model_name) if runs_dir else run_dir(task, model_name)
        path = d / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"No trained checkpoint for {task}/{model_name} at {path}. Train it first.")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.task, self.name = task, model_name
        self.cfg = task_cfg(task)
        self.classes: list[str] = ck["classes"]
        self.size: int = ck["size"]
        self.T: float = ck["temperature"]
        self.version: str = ck["version"]
        self.model = build_model(model_name, len(self.classes), self.size, pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.ood = MahalanobisOOD.from_state(ck["ood"])
        self.run_dir = d
        bg = d / "background.npy"
        self.background = np.load(bg) if bg.exists() else None
        self.metrics = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        self.lock = threading.Lock()  # forward hooks (Grad-CAM) are not thread-safe

    # ------------------------------------------------------------- core
    def preprocess(self, img: Image.Image) -> np.ndarray:
        return preprocess_pil(img, self.task, self.size)

    @torch.no_grad()
    def predict_proba_pre(self, X: np.ndarray, batch: int = 64) -> np.ndarray:
        """Calibrated probabilities for already-preprocessed uint8 (N,H,W,3) images (used by LIME/SHAP)."""
        out = []
        for i in range(0, len(X), batch):
            out.append(F.softmax(self.model(to_tensor_batch(X[i:i + batch])) / self.T, -1))
        return torch.cat(out).numpy()

    def tta_views(self, pre: np.ndarray) -> np.ndarray:
        """Test-time augmentation views, restricted to transforms the task's augmentation policy allows:
        identity, +-6 degree rotations, 0.93x / 1.07x zoom and (only where anatomically sensible) h-flip."""
        h, w = pre.shape[:2]
        views = [pre]
        for ang, sc in ((6, 1.0), (-6, 1.0), (0, 1.07), (0, 0.93)):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            views.append(cv2.warpAffine(pre, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
        if self.cfg["aug"].get("hflip"):
            views.append(pre[:, ::-1].copy())
        return np.stack(views)

    def predict(self, img: Image.Image, mc_samples: int = 20, threshold: float = LOW_CONFIDENCE_THRESHOLD,
                tta: bool = False) -> dict:
        pre = self.preprocess(img)
        x = to_tensor_batch(pre[None])
        with self.lock, torch.no_grad():
            logits = self.model(x)
            feats = self.model.forward_head(self.model.forward_features(x), pre_logits=True).numpy()
            probs = F.softmax(logits / self.T, -1).numpy()[0]
            mc = mc_dropout_predict(self.model, x, self.T, mc_samples) if mc_samples else None
        ood_score = float(self.ood.score(feats)[0])
        ood_flag = ood_score > self.ood.threshold
        # MC-dropout mean is the reported probability vector when available (better calibrated)
        p = mc["probs"][0] if mc else probs
        tta_agree = None
        if tta:  # average calibrated probabilities over augmented views; agreement is an extra stability signal
            with self.lock:
                pv = self.predict_proba_pre(self.tta_views(pre))
            p = pv.mean(0)
            tta_agree = float((pv.argmax(1) == p.argmax()).mean())
        k = int(p.argmax())
        conf = float(p[k])
        ent = float(entropy(p))
        epi = float(mc["epistemic"][0]) if mc else None
        warns = uncertainty_warnings(conf, ent, len(self.classes), epi, ood_flag, threshold)
        if tta_agree is not None and tta_agree < 0.8:
            warns.append(f"Unstable under small image transformations (only {tta_agree:.0%} of augmented views agree).")
        return dict(
            task=self.task, model=self.name, model_version=self.version, pred_index=k, pred_class=self.classes[k],
            confidence=conf, probabilities={c: float(v) for c, v in zip(self.classes, p)},
            entropy=ent, epistemic_uncertainty=epi, aleatoric_uncertainty=float(mc["aleatoric"][0]) if mc else None,
            ood_score=ood_score, ood_threshold=float(self.ood.threshold), is_ood=bool(ood_flag),
            energy=float(energy_score(logits.numpy() / self.T)[0]),
            low_confidence=conf < threshold, warnings=warns, preprocessed=pre, tta_agreement=tta_agree,
        )

    # ------------------------------------------------------------- explanations
    def cam(self, pre: np.ndarray, class_idx: int | None = None, plus: bool = False):
        from .xai.gradcam import GradCAM
        layer = target_layer(self.model, self.name)
        grid = (14 if self.name == "biomedclip" else self.size // 16) if self.name in ("vit_tiny", "biomedclip") else None
        x = to_tensor_batch(pre[None])
        with self.lock:
            g = GradCAM(self.model, layer, grid)
            try:
                return g(x, class_idx, plus)
            finally:
                g.close()


class Registry:
    """Lazy cache of loaded predictors."""

    def __init__(self):
        self._cache: dict[tuple[str, str], Predictor] = {}
        self._lock = threading.Lock()

    def get(self, task: str, model: str) -> Predictor:
        key = (task, model)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = Predictor(task, model)
            return self._cache[key]

    def invalidate(self, task: str | None = None):
        with self._lock:
            for k in [k for k in self._cache if task is None or k[0] == task]:
                del self._cache[k]
