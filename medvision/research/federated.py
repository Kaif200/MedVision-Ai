"""Federated learning simulation (FedAvg) with non-IID (Dirichlet) client partitions."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import SplitData, class_weights, load_task_data, make_loader
from ..metrics import compute_metrics
from ..models import build_model
from ..train import predict_logits


def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, seed: int = 0) -> list[np.ndarray]:
    """Smaller alpha => more skewed label distribution per client."""
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(n_clients)]
    for k in np.unique(y):
        ids = rng.permutation(np.where(y == k)[0])
        props = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(props) * len(ids)).astype(int)[:-1]
        for c, part in enumerate(np.split(ids, cuts)):
            idx[c].extend(part.tolist())
    return [np.array(i) for i in idx]


def fedavg(task: str, model_name: str = "custom_cnn", n_clients: int = 5, rounds: int = 6,
           local_epochs: int = 1, alpha: float = 0.5, size: int = 64, lr: float = 1e-3, seed: int = 0,
           max_train: int | None = 2500) -> dict:
    """Simulate FedAvg: clients never share images, only weights. Returns per-round global test metrics."""
    torch.manual_seed(seed)
    td = load_task_data(task, size=size)
    tr = td.train
    if max_train and len(tr.y) > max_train:
        sel = np.random.default_rng(seed).choice(len(tr.y), max_train, replace=False)
        tr = SplitData(tr.X[sel], tr.y[sel])
    n_cls = len(td.classes)
    parts = dirichlet_partition(tr.y, n_clients, alpha, seed)
    sizes = [len(p) for p in parts]
    glob = build_model(model_name, n_cls, size, pretrained=False)
    cw = class_weights(tr.y, n_cls)
    log = []
    for r in range(rounds):
        states = []
        for c, ids in enumerate(parts):
            if len(ids) < 8:
                continue
            m = copy.deepcopy(glob)
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            loader = make_loader(SplitData(tr.X[ids], tr.y[ids]), task, True, 32, balance=False, seed=r)
            for _ in range(local_epochs):
                for xb, yb in loader:
                    if len(yb) < 2:
                        continue
                    opt.zero_grad()
                    F.cross_entropy(m(xb), yb, weight=cw).backward()
                    opt.step()
            states.append((m.state_dict(), len(ids)))
        tot = sum(n for _, n in states)
        avg = {}
        for k, v in states[0][0].items():
            if v.dtype.is_floating_point:
                avg[k] = sum(s[k] * (n / tot) for s, n in states)
            else:
                avg[k] = states[0][0][k]
        glob.load_state_dict(avg)
        pr = F.softmax(predict_logits(glob, td.test.X), -1).numpy()
        met = compute_metrics(td.test.y, pr)
        log.append(dict(round=r + 1, accuracy=met["accuracy"], roc_auc=met["roc_auc"], f1=met["f1"]))
    return dict(task=task, model=model_name, n_clients=n_clients, alpha=alpha, rounds=rounds,
                local_epochs=local_epochs, client_sizes=sizes,
                client_label_dist=[np.bincount(tr.y[p], minlength=n_cls).tolist() for p in parts], history=log)
