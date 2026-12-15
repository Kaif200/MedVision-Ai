"""Image analysis for the reporting workflow (runs the locally trained MedVision models; no external calls).

* MR brain: the brain-tumour-type classifiers (several architectures, soft-voted, over evenly spaced axial slices).
  These models were trained on a public 4-class tumour-type set (mostly T1-weighted contrast MRI). They are NOT a general
  MRI reading system, so every output is an *unverified AI suggestion* with its limits stated.
* CT brain: there is no validated CT image model in this build. The analysis returns ``supported=False`` and the draft keeps
  the CT findings open for the radiologist instead of inventing any.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..inference import Predictor, available_models
from ..preprocess import preprocess_uint8, to_tensor_batch
from .dicom_io import Series, Study, select_slices, to_uint8

DEFAULT_MODELS = ("densenet121", "efficientnet_b0", "biomedclip")
_CACHE: dict[tuple[str, str], Predictor] = {}


def _predictor(task: str, model: str) -> Predictor:
    k = (task, model)
    if k not in _CACHE:
        _CACHE[k] = Predictor(task, model)
    return _CACHE[k]


@torch.no_grad()
def _probs_and_ood(p: Predictor, slices: list[np.ndarray]):
    pre = np.stack([preprocess_uint8(s, p.task, p.size) for s in slices])
    x = to_tensor_batch(pre)
    feats = p.model.forward_head(p.model.forward_features(x), pre_logits=True).numpy()
    probs = torch.softmax(p.model(x) / p.T, -1).numpy()
    ood = p.ood.score(feats) > p.ood.threshold
    return probs, ood


def analyze(study: Study, series: Series | None = None, models: tuple[str, ...] | None = None, n_slices: int = 9) -> dict:
    t0 = time.perf_counter()
    series = series or study.main_series()
    modality = series.modality
    idx = select_slices(series, n_slices)
    out = dict(modality=modality, series_uid=series.uid, series_description=series.description, n_slices_total=series.n,
               slices_used=idx, supported=False, observations=[], warnings=[], suggestions=[], model_agreement=None, timing={})
    if modality != "MR":
        out["warnings"].append("No validated CT image-analysis model is available in this build: all CT findings must be entered by the radiologist.")
        out["timing"] = dict(total_s=round(time.perf_counter() - t0, 3))
        return out

    task = "brain_mri"
    avail = available_models(task)
    chosen = [m for m in (models or DEFAULT_MODELS) if m in avail] or avail[:2]
    if not chosen:
        out["warnings"].append("No trained brain MRI model found; run training first.")
        return out
    slices = [to_uint8(series.instances[i]) for i in idx]
    out["slices_preview_index"] = idx
    per_model, ood_frac = {}, []
    t_inf = time.perf_counter()
    for m in chosen:
        p = _predictor(task, m)
        pr, ood = _probs_and_ood(p, slices)
        per_model[m] = pr
        ood_frac.append(float(ood.mean()))
    out["timing"]["inference_s"] = round(time.perf_counter() - t_inf, 3)
    classes = _predictor(task, chosen[0]).classes
    stack = np.stack([per_model[m] for m in chosen])        # (models, slices, classes)
    mean = stack.mean((0, 1))
    slice_votes = stack.mean(0).argmax(1)                    # (slices,)
    model_votes = stack.mean(1).argmax(1)                    # (models,)
    k = int(mean.argmax())
    nt = classes.index("No Tumor")
    top = classes[k]
    support = float((slice_votes == k).mean())
    agree = float((model_votes == k).mean())
    out.update(supported=True, classes=classes, probabilities={c: float(v) for c, v in zip(classes, mean)}, models_used=chosen,
               model_agreement=agree, slice_support=support, ood_fraction=float(np.mean(ood_frac)),
               top_class=top, top_probability=float(mean[k]))

    desc = (series.description or "").lower()
    if not any(t in desc for t in ("t1", "post", "gad", "contrast", "mprage")):
        out["warnings"].append(f"Series '{series.description or 'unnamed'}' is not clearly a T1 / post-contrast sequence; the model was trained mainly on T1-weighted contrast MRI, so reliability is lower.")
    if np.mean(ood_frac) > 0.5:
        out["warnings"].append("Most sampled slices look unlike the training data (out-of-distribution): treat the AI output as unreliable.")
    if agree < 1.0:
        out["warnings"].append(f"Models disagree ({int(round(agree * len(chosen)))}/{len(chosen)} agree on the top class).")

    if top != "No Tumor":
        conf = "high" if mean[k] >= 0.8 and agree == 1.0 else "moderate" if mean[k] >= 0.6 else "low"
        out["suggestions"].append(dict(kind="tumour_pattern", label=top, probability=float(mean[k]), confidence=conf,
                                       slices=[idx[i] for i in np.where(slice_votes == k)[0]]))
        out["observations"].append(dict(
            text=f"AI suggests a {top.lower()}-type lesion pattern (mean probability {mean[k]:.0%}; {support:.0%} of sampled slices and "
                 f"{agree:.0%} of models agree). Unverified: requires radiologist confirmation of presence, location, size and laterality.",
            kind="ai_suggestion", confidence=conf, label=top))
        out["critical_potential"] = bool(mean[k] >= 0.8 and agree == 1.0 and support >= 0.6)
    else:
        out["observations"].append(dict(
            text=f"AI found no tumour-type pattern on the sampled slices (No Tumor probability {mean[nt]:.0%}). This does not exclude other pathology "
                 "(infarct, haemorrhage, demyelination, etc.), which this model cannot assess.",
            kind="ai_negative", confidence="moderate" if mean[nt] >= 0.8 else "low", label="No Tumor"))
        out["critical_potential"] = False
    out["timing"]["total_s"] = round(time.perf_counter() - t0, 3)
    return out
