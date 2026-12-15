"""Adversarial fine-tuning with the open-source `torchattacks` library (PGD adversarial training, Madry et al.)."""
from __future__ import annotations

import argparse
import copy
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMAGENET_MEAN, IMAGENET_STD, ensure_dirs, run_dir, task_cfg
from .data import class_weights, load_task_data, make_loader, verify_no_leakage
from .models import build_model
from .train import finalize_model
from .inference import Predictor

log = logging.getLogger("medvision.adv")


class PixelSpace(nn.Module):
    """Wraps a model so it accepts [0,1] images (what torchattacks expects) and normalises internally."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("m", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.m) / self.s)


def adversarial_finetune(task: str, base: str = "mobilenet_v2", size: int = 64, epochs: int = 4, eps: float = 2 / 255,
                         steps: int = 3, lr: float = 1e-4, seed: int = 42, max_train: int | None = None) -> dict:
    import torchattacks
    ensure_dirs()
    torch.manual_seed(seed)
    cfg = task_cfg(task)
    n_cls = len(cfg["classes"])
    pred = Predictor(task, base)  # start from the standard-trained checkpoint
    size = pred.size
    td = load_task_data(task, size=size, seed=seed)
    if max_train and len(td.train.y) > max_train:
        sel = np.random.default_rng(seed).choice(len(td.train.y), max_train, replace=False)
        td.train.X, td.train.y = td.train.X[sel], td.train.y[sel]
    leak = verify_no_leakage(td)
    model = copy.deepcopy(pred.model)
    wrapped = PixelSpace(model)
    atk = torchattacks.PGD(wrapped, eps=eps, alpha=2.5 * eps / steps, steps=steps, random_start=True)
    cw = class_weights(td.train.y, n_cls)
    loader = make_loader(td.train, task, True, 64, balance=False, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mean, std = wrapped.m, wrapped.s
    best, best_state, history, t0 = (1e9, 0), None, [], time.time()
    from .train import predict_logits
    for ep in range(epochs):
        tl = tc = tn = 0
        for xb, yb in loader:
            x01 = (xb * std + mean).clamp(0, 1)
            model.eval()                       # craft the attack with BN in eval mode
            adv = atk(x01, yb)
            model.train()
            opt.zero_grad()
            # 50 % clean + 50 % adversarial keeps clean accuracy from collapsing
            logits = wrapped(torch.cat([x01, adv]))
            loss = F.cross_entropy(logits, torch.cat([yb, yb]), weight=cw)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
            tc += (logits.argmax(1)[:len(yb)] == yb).sum().item()
            tn += len(yb)
        model.eval()
        vl = predict_logits(model, td.val.X)
        vloss = F.cross_entropy(vl, torch.tensor(td.val.y), weight=cw).item()
        rec = dict(epoch=ep + 1, train_loss=tl / tn, train_acc=tc / tn, val_loss=vloss,
                   val_acc=float((vl.argmax(1).numpy() == td.val.y).mean()), val_auc=float("nan"))
        history.append(rec)
        log.info("[%s/%s_adv] ep %d/%d loss %.3f val acc %.3f (%.0fs)", task, base, ep + 1, epochs, rec["train_loss"], rec["val_acc"], time.time() - t0)
        if vloss < best[0]:
            best, best_state = (vloss, ep + 1), copy.deepcopy(model.state_dict())
    name = f"{base}_adv"
    out = run_dir(task, name)
    out.mkdir(parents=True, exist_ok=True)
    return finalize_model(task, name, model, best_state, history, td, size, out, lr, epochs, "loss", best[1], seed,
                          True, leak, t0, cw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--base", default="mobilenet_v2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for t in a.tasks:
        adversarial_finetune(t, a.base, epochs=a.epochs, max_train=a.max_train)


if __name__ == "__main__":
    main()
