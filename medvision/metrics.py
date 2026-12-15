"""Evaluation metrics, bootstrap confidence intervals, calibration and subgroup analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)


def _auc(y, p, n):
    try:
        if n == 2:
            return float(roc_auc_score(y, p[:, 1]))
        return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(n))))
    except ValueError:
        return float("nan")


def _ap(y, p, n):
    try:
        if n == 2:
            return float(average_precision_score(y, p[:, 1]))
        Y = np.eye(n)[y]
        return float(average_precision_score(Y, p, average="macro"))
    except ValueError:
        return float("nan")


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((probs - np.eye(probs.shape[1])[y]) ** 2, axis=1)))


def reliability_curve(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = {"confidence": [], "accuracy": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out["confidence"].append(float(conf[m].mean()))
            out["accuracy"].append(float(acc[m].mean()))
            out["count"].append(int(m.sum()))
    return out


def compute_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    """Scalar metrics + confusion matrix. Sensitivity/specificity are per class (one-vs-rest);
    the headline values are for the positive class (binary) or macro-averaged (multiclass)."""
    y = np.asarray(y)
    n = probs.shape[1]
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(n)))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(n)), zero_division=0)
    spec = []
    for k in range(n):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        spec.append(float(tn / (tn + fp)) if (tn + fp) else float("nan"))
    spec = np.array(spec)
    headline = 1 if n == 2 else None
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(np.nanmean(rec)),
        "precision": float(prec[headline]) if headline else float(prec.mean()),
        "recall": float(rec[headline]) if headline else float(rec.mean()),
        "sensitivity": float(rec[headline]) if headline else float(rec.mean()),
        "specificity": float(spec[headline]) if headline else float(np.nanmean(spec)),
        "f1": float(f1[headline]) if headline else float(f1.mean()),
        "f1_macro": float(f1.mean()),
        "roc_auc": _auc(y, probs, n),
        "avg_precision": _ap(y, probs, n),
        "brier": brier_score(probs, y),
        "ece": expected_calibration_error(probs, y),
        "per_class": {int(k): dict(precision=float(prec[k]), sensitivity=float(rec[k]),
                                   specificity=float(spec[k]), f1=float(f1[k]), support=int(sup[k]))
                      for k in range(n)},
        "confusion_matrix": cm.tolist(),
    }
    return out


def bootstrap_ci(y: np.ndarray, probs: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0, keys=("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")) -> dict:
    """Percentile bootstrap over test images -> {metric: [lo, hi]}."""
    rng = np.random.default_rng(seed)
    N = len(y)
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        if len(np.unique(y[idx])) < 2:
            continue
        m = compute_metrics(y[idx], probs[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))]
            for k, v in vals.items() if v}


def curves(y: np.ndarray, probs: np.ndarray, max_points: int = 200) -> dict:
    """ROC and precision-recall curves (one-vs-rest per class), thinned for JSON storage."""
    n = probs.shape[1]
    roc, pr = {}, {}
    for k in range(n):
        yk = (y == k).astype(int)
        if yk.min() == yk.max():
            continue
        fpr, tpr, _ = roc_curve(yk, probs[:, k])
        p, r, _ = precision_recall_curve(yk, probs[:, k])
        si = np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int)
        sj = np.linspace(0, len(p) - 1, min(max_points, len(p))).astype(int)
        roc[k] = {"fpr": fpr[si].tolist(), "tpr": tpr[si].tolist()}
        pr[k] = {"precision": p[sj].tolist(), "recall": r[sj].tolist()}
    return {"roc": roc, "pr": pr}


def subgroup_metrics(y: np.ndarray, probs: np.ndarray, groups) -> pd.DataFrame:
    """Per-subgroup performance (e.g. sex, age band, scanner) when metadata is available."""
    groups = np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        if m.sum() < 10:
            continue
        mm = compute_metrics(y[m], probs[m])
        rows.append(dict(group=g, n=int(m.sum()), accuracy=mm["accuracy"], sensitivity=mm["sensitivity"],
                         specificity=mm["specificity"], roc_auc=mm["roc_auc"], ece=mm["ece"]))
    return pd.DataFrame(rows)


def full_report(y: np.ndarray, probs: np.ndarray, n_boot: int = 500) -> dict:
    m = compute_metrics(y, probs)
    m["ci95"] = bootstrap_ci(y, probs, n_boot=n_boot)
    m["curves"] = curves(y, probs)
    m["reliability"] = reliability_curve(probs, y)
    return m
