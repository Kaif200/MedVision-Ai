"""Training pipeline: trains one model on one task and writes checkpoint + evaluation artefacts."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEFAULT_IMG_SIZE, MODEL_NAMES, TASKS, ensure_dirs, run_dir, task_cfg
from .data import class_weights, load_task_data, make_loader, verify_no_leakage
from .metrics import compute_metrics, full_report
from .models import build_model, count_params
from .preprocess import to_tensor_batch
from .uncertainty import MahalanobisOOD, extract_features, fit_temperature

log = logging.getLogger("medvision.train")


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch: int = 128) -> torch.Tensor:
    model.eval()
    out = [model(to_tensor_batch(X[i:i + batch])) for i in range(0, len(X), batch)]
    return torch.cat(out)


def train_model(task: str, model_name: str, epochs: int = 6, batch_size: int = 64, lr: float | None = None,
                size: int = DEFAULT_IMG_SIZE, seed: int = 42, pretrained: bool = True,
                max_train: int | None = None, imbalance: str = "loss", progress_cb=None,
                out_dir=None) -> dict:
    """imbalance: 'loss' (class-weighted CE), 'sampler' (weighted resampling) or 'none'."""
    ensure_dirs()
    cfg = task_cfg(task)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = out_dir or run_dir(task, model_name)
    out.mkdir(parents=True, exist_ok=True)
    n_cls = len(cfg["classes"])

    td = load_task_data(task, size=size, seed=seed, max_train=max_train)
    leak = verify_no_leakage(td)
    log.info("[%s/%s] train=%d val=%d test=%d leakage-check=%s", task, model_name,
             len(td.train.y), len(td.val.y), len(td.test.y), leak)

    model = build_model(model_name, n_cls, size, pretrained=pretrained)
    lr = lr or (2e-3 if model_name == "custom_cnn" else 4e-4)
    tr_loader = make_loader(td.train, task, True, batch_size, balance=(imbalance == "sampler"), seed=seed)
    cw = class_weights(td.train.y, n_cls) if imbalance == "loss" else None
    crit = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader),
                                                pct_start=0.2)
    history, best, best_state = [], (1e9, -1), None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in tr_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(yb)
            tc += (logits.argmax(1) == yb).sum().item()
            tn += len(yb)
        vl = predict_logits(model, td.val.X)
        vy = torch.tensor(td.val.y)
        vloss = F.cross_entropy(vl, vy, weight=cw).item()
        vm = compute_metrics(td.val.y, F.softmax(vl, -1).numpy())
        rec = dict(epoch=ep + 1, train_loss=tl / tn, train_acc=tc / tn, val_loss=vloss,
                   val_acc=vm["accuracy"], val_auc=vm["roc_auc"], seconds=time.time() - t0)
        history.append(rec)
        log.info("[%s/%s] ep %d/%d  loss %.3f acc %.3f | val loss %.3f acc %.3f auc %.3f  (%.0fs)", task,
                 model_name, ep + 1, epochs, rec["train_loss"], rec["train_acc"], vloss, rec["val_acc"],
                 rec["val_auc"], rec["seconds"])
        if vloss < best[0]:
            best, best_state = (vloss, ep + 1), copy.deepcopy(model.state_dict())
        if progress_cb:
            progress_cb(dict(task=task, model=model_name, **rec, epochs=epochs))

    return finalize_model(task, model_name, model, best_state, history, td, size, out, lr, epochs, imbalance,
                          best[1], seed, pretrained, leak, t0, cw)


def finalize_model(task, model_name, model, best_state, history, td, size, out, lr, epochs, imbalance, best_epoch,
                   seed, pretrained, leak, t0, cw=None, cache=None) -> dict:
    """Shared post-training stage: temperature scaling, test evaluation, OOD fit, checkpoint + metrics."""
    cfg = task_cfg(task)
    n_cls = len(cfg["classes"])
    best = (None, best_epoch)
    model.load_state_dict(best_state)
    model.eval()

    # ---- post-hoc calibration (temperature) on validation logits
    # `cache` (frozen-backbone probes): precomputed {'val_logits','test_logits','train_feats','val_feats'}
    vlog = cache["val_logits"] if cache else predict_logits(model, td.val.X)
    T = fit_temperature(vlog, torch.tensor(td.val.y))
    # ---- test evaluation
    tlog = cache["test_logits"] if cache else predict_logits(model, td.test.X)
    probs_raw = F.softmax(tlog, -1).numpy()
    probs = F.softmax(tlog / T, -1).numpy()
    test_metrics = full_report(td.test.y, probs)
    test_metrics["ece_uncalibrated"] = compute_metrics(td.test.y, probs_raw)["ece"]
    val_metrics = compute_metrics(td.val.y, F.softmax(vlog / T, -1).numpy())

    # ---- OOD detector (Mahalanobis in feature space), threshold from held-out validation scores
    ftr = cache["train_feats"] if cache else extract_features(model, to_tensor_batch(td.train.X))
    fva = cache["val_feats"] if cache else extract_features(model, to_tensor_batch(td.val.X))
    ood = MahalanobisOOD().fit(ftr, td.train.y, n_cls).calibrate(fva, 0.95)

    rng = np.random.default_rng(seed)
    bg = td.train.X[rng.choice(len(td.train.X), min(32, len(td.train.X)), replace=False)]
    np.save(out / "background.npy", bg)

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    digest = hashlib.sha256(b"".join(v.numpy().tobytes() for v in best_state.values())).hexdigest()[:8]
    version = f"{model_name}-{created[:10].replace('-', '')}-{digest}"
    ckpt = dict(state_dict=best_state, model_name=model_name, task=task, classes=cfg["classes"], size=size,
                temperature=T, ood=ood.state(), version=version, created=created, best_epoch=best[1],
                seed=seed, pretrained=pretrained)
    torch.save(ckpt, out / "best.pt")

    np.savez(out / "test_predictions.npz", y=td.test.y, probs=probs, logits=tlog.numpy())
    summary = dict(task=task, model=model_name, version=version, created=created, size=size,
                   epochs=epochs, best_epoch=best[1], lr=lr, imbalance=imbalance, temperature=T,
                   params=count_params(model), train_seconds=time.time() - t0, n_train=len(td.train.y),
                   n_val=len(td.val.y), n_test=len(td.test.y), split_note=td.split_note, leakage_check=leak,
                   val=val_metrics, test=test_metrics, ood_threshold=ood.threshold)
    (out / "metrics.json").write_text(json.dumps(summary, indent=1))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    log.info("[%s/%s] TEST acc %.3f auc %.3f f1 %.3f ece %.3f (T=%.2f) version=%s", task, model_name,
             test_metrics["accuracy"], test_metrics["roc_auc"], test_metrics["f1"], test_metrics["ece"], T, version)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train MedVision models")
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--models", nargs="+", default=["custom_cnn", "resnet50"], choices=MODEL_NAMES)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--imbalance", default="loss", choices=["loss", "sampler", "none"])
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for m in a.models:
        train_model(a.task, m, a.epochs, a.batch_size, a.lr, a.size, a.seed, not a.no_pretrained,
                    a.max_train, a.imbalance)


if __name__ == "__main__":
    main()
