"""SHAP and LIME explanations + helpers that turn all methods into comparable [0,1] heatmaps."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ..preprocess import to_tensor_batch
from .gradcam import overlay_heatmap


def _norm01(a: np.ndarray) -> np.ndarray:
    a = a - a.min()
    return (a / (a.max() + 1e-8)).astype(np.float32)


def shap_heatmap(pred, pre: np.ndarray, class_idx: int, n_background: int = 16, nsamples: int = 40,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """GradientExplainer SHAP (expected gradients). Returns (positive-evidence heatmap [0,1],
    signed pixel map summed over channels)."""
    import shap
    bg = pred.background
    if bg is None:
        raise RuntimeError("No background images stored for this model.")
    rng = np.random.default_rng(seed)
    bg = bg[rng.choice(len(bg), min(n_background, len(bg)), replace=False)]
    x = to_tensor_batch(pre[None])
    model = pred.model
    model.eval()
    with pred.lock:
        expl = shap.GradientExplainer(model, to_tensor_batch(bg))
        sv = expl.shap_values(x, nsamples=nsamples)
    sv = np.asarray(sv[class_idx] if isinstance(sv, list) else sv)
    # shap>=0.45 returns (N,C,H,W,n_out); older returns list[(N,C,H,W)]
    if sv.ndim == 5:
        sv = sv[..., class_idx]
    signed = sv[0].sum(0)  # (H,W)
    pos = np.clip(signed, 0, None)
    return _norm01(cv2.GaussianBlur(pos, (3, 3), 0)), signed


def lime_heatmap(pred, pre: np.ndarray, class_idx: int, num_samples: int = 400, seed: int = 0):
    """LIME (superpixel perturbation). Returns (heatmap [0,1] from superpixel weights, mask of top
    positive superpixels)."""
    from lime import lime_image
    from skimage.segmentation import quickshift

    def seg(im):
        return quickshift(im, kernel_size=2, max_dist=8, ratio=0.3)

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    exp = explainer.explain_instance(pre, lambda b: pred.predict_proba_pre(np.asarray(b, np.uint8)),
                                     labels=(class_idx,), top_labels=None, num_samples=num_samples,
                                     segmentation_fn=seg, batch_size=100)
    segments = exp.segments
    heat = np.zeros(segments.shape, np.float32)
    for sid, w in exp.local_exp[class_idx]:
        heat[segments == sid] = w
    mask = np.zeros(heat.shape, bool)
    if (heat > 0).any():
        mask = heat >= np.quantile(heat[heat > 0], 0.5)
    return _norm01(np.clip(heat, 0, None)), mask


def explain_all(pred, pre: np.ndarray, class_idx: int | None = None, methods=("gradcam", "gradcampp"),
                out_size: int = 256, lime_samples: int = 400, shap_samples: int = 40) -> dict:
    """Compute requested explanation methods. Returns {method: {'heatmap': HxW float, 'overlay': uint8}}."""
    res: dict = {}
    for m in methods:
        if m in ("gradcam", "gradcampp"):
            heat, ci, _ = pred.cam(pre, class_idx, plus=(m == "gradcampp"))
            class_idx = ci if class_idx is None else class_idx
        elif m == "shap":
            if class_idx is None:
                class_idx = int(pred.predict_proba_pre(pre[None])[0].argmax())
            heat, _ = shap_heatmap(pred, pre, class_idx, nsamples=shap_samples)
        elif m == "lime":
            if class_idx is None:
                class_idx = int(pred.predict_proba_pre(pre[None])[0].argmax())
            heat, _ = lime_heatmap(pred, pre, class_idx, num_samples=lime_samples)
        else:
            raise ValueError(f"Unknown explanation method '{m}'")
        res[m] = {"heatmap": heat, "overlay": overlay_heatmap(pre, heat, out_size=out_size)}
    res["_class_idx"] = class_idx
    return res
