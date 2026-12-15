"""Linear-probe training of the frozen open-source BiomedCLIP backbone (features cached once)."""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TASKS, ensure_dirs, run_dir, task_cfg
from .data import class_weights, load_task_data, verify_no_leakage
from .models import build_model
from .preprocess import to_tensor_batch
from .train import finalize_model

log = logging.getLogger("medvision.probe")


@torch.no_grad()
def backbone_features(model, X: np.ndarray, batch: int = 64, flip: bool = False) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        x = to_tensor_batch(X[i:i + batch])
        if flip:
            x = x.flip(-1)
        out.append(model.forward_head(model.forward_features(x), pre_logits=True))
    return torch.cat(out)


def train_probe(task: str, size: int = 128, epochs: int = 300, lr: float = 1e-2, seed: int = 42,
                model_name: str = "biomedclip") -> dict:
    ensure_dirs()
    torch.manual_seed(seed)
    cfg = task_cfg(task)
    n_cls = len(cfg["classes"])
    td = load_task_data(task, size=size, seed=seed)
    leak = verify_no_leakage(td)
    model = build_model(model_name, n_cls, size)
    t0 = time.time()
    feats = {}
    cdir = Path("runs") / "_featcache"; cdir.mkdir(parents=True, exist_ok=True)

    def cached(tag, X, flip=False):  # survive interrupted runs: features are expensive on CPU
        f = cdir / f"{task}_{size}_{tag}.pt"
        if f.exists():
            return torch.load(f)
        t = backbone_features(model, X, flip=flip); torch.save(t, f); return t

    for s in ("train", "val", "test"):
        feats[s] = cached(s, td.split(s).X)
        log.info("[%s] %s features %s (%.0fs)", task, s, tuple(feats[s].shape), time.time() - t0)
    # hflip-augmented copies of the training features (only where flips are anatomically acceptable)
    Xtr, ytr = feats["train"], torch.tensor(td.train.y)
    if cfg["aug"].get("hflip"):
        Xtr = torch.cat([Xtr, cached('train_flip', td.train.X, flip=True)])
        ytr = torch.cat([ytr, ytr])
    cw = class_weights(td.train.y, n_cls)
    yv = torch.tensor(td.val.y)
    head = model.head
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    best, best_state, history = (1e9, 0), None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            F.cross_entropy(head(model.drop(Xtr[idx])), ytr[idx], weight=cw).backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                vl = head(feats["val"])
                vloss = F.cross_entropy(vl, yv, weight=cw).item()
                tl = head(feats["train"])
            rec = dict(epoch=(ep + 1) // 10, train_loss=F.cross_entropy(tl, torch.tensor(td.train.y), weight=cw).item(),
                       train_acc=(tl.argmax(1).numpy() == td.train.y).mean().item(), val_loss=vloss,
                       val_acc=(vl.argmax(1).numpy() == td.val.y).mean().item(), val_auc=float("nan"))
            history.append(rec)
            if vloss < best[0]:
                best, best_state = (vloss, rec["epoch"]), {k: v.clone() for k, v in model.state_dict().items()}
    log.info("[%s/%s] best val loss %.3f", task, model_name, best[0])
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        cache = dict(val_logits=head(feats["val"]), test_logits=head(feats["test"]),
                     train_feats=feats["train"].numpy(), val_feats=feats["val"].numpy())
    return finalize_model(task, model_name, model, best_state, history, td, size, run_dir(task, model_name),
                          lr, epochs, "loss", best[1], seed, True, leak, t0, cw, cache=cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for t in a.tasks:
        run_dir(t, "biomedclip").mkdir(parents=True, exist_ok=True)
        train_probe(t, a.size)


if __name__ == "__main__":
    main()
