"""Explainability consistency evaluation: agreement between methods and stability under perturbation."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import spearmanr

from ..xai.explain import explain_all


def top_iou(a: np.ndarray, b: np.ndarray, frac: float = 0.2) -> float:
    ta, tb = a >= np.quantile(a, 1 - frac), b >= np.quantile(b, 1 - frac)
    return float((ta & tb).sum() / max((ta | tb).sum(), 1))


def _rho(a, b):
    r = spearmanr(a.ravel(), b.ravel()).statistic
    return 0.0 if np.isnan(r) else float(r)


def method_agreement(pred, X: np.ndarray, methods=("gradcam", "gradcampp", "shap", "lime"), n: int = 12,
                     lime_samples: int = 200, shap_samples: int = 20) -> dict:
    """Mean pairwise Spearman rho and top-20% IoU between methods, over n images."""
    pairs = list(itertools.combinations(methods, 2))
    rho = {f"{a}~{b}": [] for a, b in pairs}
    iou = {f"{a}~{b}": [] for a, b in pairs}
    for x in X[:n]:
        e = explain_all(pred, x, None, methods, lime_samples=lime_samples, shap_samples=shap_samples)
        for a, b in pairs:
            rho[f"{a}~{b}"].append(_rho(e[a]["heatmap"], e[b]["heatmap"]))
            iou[f"{a}~{b}"].append(top_iou(e[a]["heatmap"], e[b]["heatmap"]))
    return {"spearman": {k: float(np.mean(v)) for k, v in rho.items()},
            "top20_iou": {k: float(np.mean(v)) for k, v in iou.items()}, "n_images": min(n, len(X))}


def stability(pred, X: np.ndarray, methods=("gradcam", "gradcampp"), n: int = 20, sigma: float = 3.0,
              seed: int = 0) -> dict:
    """Do small, visually-negligible noise perturbations (sigma grey-levels) change the explanation?"""
    rng = np.random.default_rng(seed)
    out = {m: [] for m in methods}
    for x in X[:n]:
        noisy = np.clip(x + rng.normal(0, sigma, x.shape), 0, 255).astype(np.uint8)
        e0 = explain_all(pred, x, None, methods)
        e1 = explain_all(pred, noisy, e0["_class_idx"], methods)
        for m in methods:
            out[m].append(_rho(e0[m]["heatmap"], e1[m]["heatmap"]))
    return {m: {"mean_spearman": float(np.mean(v)), "min_spearman": float(np.min(v))} for m, v in out.items()}


def cross_model_agreement(preds: dict, X: np.ndarray, n: int = 12, method: str = "gradcampp") -> dict:
    """Do different architectures attend to the same regions? Mean Spearman of heatmaps between models."""
    maps = {name: [explain_all(p, x, None, (method,))[method]["heatmap"] for x in X[:n]] for name, p in preds.items()}
    return {f"{a}~{b}": float(np.mean([_rho(u, v) for u, v in zip(maps[a], maps[b])]))
            for a, b in itertools.combinations(maps, 2)}


def deletion_faithfulness(pred, X: np.ndarray, method: str = "gradcampp", frac: float = 0.2, n: int = 20,
                          seed: int = 0) -> dict:
    """Faithfulness (deletion test): occlude the top-`frac` most-highlighted pixels with the image mean and
    measure the drop in the predicted-class probability; compare with occluding a random region of equal
    size. A faithful explanation should cause a larger drop than random occlusion."""
    rng = np.random.default_rng(seed)
    drops_x, drops_r = [], []
    for x in X[:n]:
        p0 = pred.predict_proba_pre(x[None])[0]
        k = int(p0.argmax())
        heat = explain_all(pred, x, k, (method,))[method]["heatmap"]
        thr = np.quantile(heat, 1 - frac)
        masks = {"x": heat >= thr, "r": rng.permutation(heat.size).reshape(heat.shape) < frac * heat.size}
        for name, m in masks.items():
            xm = x.copy()
            xm[m] = x.reshape(-1, 3).mean(0).astype(np.uint8)
            d = float(p0[k] - pred.predict_proba_pre(xm[None])[0][k])
            (drops_x if name == "x" else drops_r).append(d)
    return {"explanation_drop": float(np.mean(drops_x)), "random_drop": float(np.mean(drops_r)), "n": len(drops_x)}
