"""Self-supervised pre-training (SimCLR) of the custom CNN, evaluated in a label-scarce regime."""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from ..config import IMAGENET_MEAN, IMAGENET_STD
from ..data import SplitData, class_weights, load_task_data, make_loader
from ..metrics import compute_metrics
from ..models import CustomCNN
from ..train import predict_logits


class _TwoView(Dataset):
    def __init__(self, X):
        self.X = X
        # modality-safe SimCLR augmentations (no hue shifts: colour carries diagnostic info)
        self.tf = A.Compose([
            A.RandomResizedCrop(size=(X.shape[1], X.shape[2]), scale=(0.5, 1.0), p=1.0),
            A.Affine(rotate=(-10, 10), p=0.5),
            A.RandomBrightnessContrast(0.3, 0.3, p=0.8),
            A.GaussianBlur(blur_limit=(3, 5), p=0.4),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.4),
            A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.tf(image=self.X[i])["image"], self.tf(image=self.X[i])["image"]


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    n = z1.shape[0]
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, tgt)


def pretrain(task: str, epochs: int = 15, size: int = 64, batch: int = 128, seed: int = 0,
             max_images: int = 4000) -> CustomCNN:
    """Contrastive pre-training on UNLABELLED training images (labels are never touched)."""
    torch.manual_seed(seed)
    td = load_task_data(task, size=size)
    X = td.train.X[:max_images]
    enc = CustomCNN(len(td.classes))
    proj = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 64))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-5)
    loader = DataLoader(_TwoView(X), batch_size=batch, shuffle=True, drop_last=True)
    for ep in range(epochs):
        enc.train()
        tot = 0.0
        for a, b in loader:
            opt.zero_grad()
            za = proj(enc.forward_head(enc.forward_features(a), pre_logits=True))
            zb = proj(enc.forward_head(enc.forward_features(b), pre_logits=True))
            loss = nt_xent(za, zb)
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"[ssl/{task}] epoch {ep + 1}/{epochs} contrastive loss {tot / len(loader):.3f}")
    return enc


def finetune_eval(model: CustomCNN, td, frac: float, epochs: int = 12, seed: int = 0, lr: float = 1e-3) -> dict:
    """Fine-tune with only `frac` of the labelled training data and evaluate on the test split."""
    rng = np.random.default_rng(seed)
    idx = []
    for k in np.unique(td.train.y):  # stratified subset
        ids = np.where(td.train.y == k)[0]
        idx.extend(rng.choice(ids, max(2, int(len(ids) * frac)), replace=False))
    idx = np.array(idx)
    sub = SplitData(td.train.X[idx], td.train.y[idx])
    cw = class_weights(sub.y, len(td.classes))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = make_loader(sub, td.task, True, 32, balance=False, seed=seed)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            if len(yb) < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(model(xb), yb, weight=cw).backward()
            opt.step()
    p = F.softmax(predict_logits(model, td.test.X), -1).numpy()
    m = compute_metrics(td.test.y, p)
    return dict(n_labelled=len(idx), accuracy=m["accuracy"], roc_auc=m["roc_auc"], f1=m["f1"])


def ssl_vs_scratch(task: str, fractions=(0.05, 0.1, 0.25), ssl_epochs: int = 15, size: int = 64) -> dict:
    td = load_task_data(task, size=size)
    enc = pretrain(task, ssl_epochs, size)
    state = {k: v.clone() for k, v in enc.state_dict().items() if not k.startswith("fc2")}
    out = {"task": task, "ssl_epochs": ssl_epochs, "results": []}
    for f in fractions:
        a = CustomCNN(len(td.classes))
        a.load_state_dict(state, strict=False)
        torch.manual_seed(0)
        b = CustomCNN(len(td.classes))
        out["results"].append(dict(label_fraction=f, ssl=finetune_eval(a, td, f), scratch=finetune_eval(b, td, f)))
    return out
