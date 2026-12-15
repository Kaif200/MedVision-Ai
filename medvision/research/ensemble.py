"""Ensemble learning: soft-voting over saved test-set probabilities of the individually trained models
(all evaluated on the identical test split), plus a live ensemble predictor for inference."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from ..config import MODEL_NAMES, run_dir
from ..metrics import full_report


def load_preds(task: str, models=None) -> dict:
    out = {}
    for m in models or MODEL_NAMES:
        f = run_dir(task, m) / "test_predictions.npz"
        if f.exists():
            z = np.load(f)
            out[m] = (z["y"], z["probs"])
    return out


def evaluate_ensemble(task: str, models=None, weights: dict | None = None, save: bool = True) -> dict:
    preds = load_preds(task, models)
    if len(preds) < 2:
        raise RuntimeError("Need at least two trained models for an ensemble.")
    ys = [v[0] for v in preds.values()]
    assert all((ys[0] == y).all() for y in ys), "Models were evaluated on different test sets!"
    w = np.array([(weights or {}).get(m, 1.0) for m in preds], float)
    w /= w.sum()
    probs = sum(wi * p for wi, (_, p) in zip(w, preds.values()))
    rep = full_report(ys[0], probs)
    rep.update(members=list(preds), weights=w.tolist())
    if save:
        d = run_dir(task, "ensemble")
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(json.dumps(rep, indent=1))
        np.savez(d / "test_predictions.npz", y=ys[0], probs=probs)
    return rep


def predict_ensemble(registry, task: str, img: Image.Image, models: list[str], mc_samples: int = 0) -> dict:
    """Average probabilities of several models for one image; also reports inter-model disagreement."""
    results = [registry.get(task, m).predict(img, mc_samples=mc_samples) for m in models]
    classes = list(results[0]["probabilities"])
    P = np.array([[r["probabilities"][c] for c in classes] for r in results])
    mean = P.mean(0)
    k = int(mean.argmax())
    return dict(task=task, models=models, pred_class=classes[k], confidence=float(mean[k]),
                probabilities=dict(zip(classes, mean.tolist())),
                agreement=float(np.mean([r["pred_class"] == classes[k] for r in results])),
                members=[{kk: r[kk] for kk in ("model", "pred_class", "confidence", "is_ood")} for r in results])
