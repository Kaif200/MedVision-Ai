"""Uncertainty estimation, temperature scaling and out-of-distribution (OOD) detection."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import enable_mc_dropout


# ------------------------------------------------------------------ calibration
def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Temperature scaling (Guo et al. 2017): single scalar T minimising NLL on the validation set."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20).item())


# ------------------------------------------------------------------ predictive uncertainty
def entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -(p * np.log(p + eps)).sum(-1)


@torch.no_grad()
def mc_dropout_predict(model, x: torch.Tensor, T: float = 1.0, n: int = 20) -> dict:
    """Monte-Carlo dropout: mean prediction, predictive entropy (total), expected entropy (aleatoric)
    and mutual information (epistemic)."""
    enable_mc_dropout(model)
    ps = torch.stack([F.softmax(model(x) / T, -1) for _ in range(n)]).numpy()  # (n,B,C)
    model.eval()
    mean = ps.mean(0)
    total = entropy(mean)
    aleatoric = entropy(ps).mean(0)
    return {"probs": mean, "entropy": total, "aleatoric": aleatoric, "epistemic": total - aleatoric,
            "std": ps.std(0)}


# ------------------------------------------------------------------ OOD
@torch.no_grad()
def extract_features(model, X: torch.Tensor, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        f = model.forward_head(model.forward_features(X[i:i + batch]), pre_logits=True)
        out.append(f.float().numpy())
    return np.concatenate(out)


def energy_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Negative free energy (Liu et al. 2020): higher = more in-distribution."""
    z = logits / T
    m = z.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(z - m).sum(1)))


class MahalanobisOOD:
    """Class-conditional Gaussians with shared (shrunk) covariance in penultimate-feature space
    (Lee et al. 2018). Score = min over classes of the squared Mahalanobis distance; larger => more OOD."""

    def __init__(self):
        self.means = None
        self.prec = None
        self.threshold = None

    def fit(self, feats: np.ndarray, y: np.ndarray, n_classes: int, shrink: float = 0.1):
        d = feats.shape[1]
        self.means = np.stack([feats[y == k].mean(0) for k in range(n_classes)])
        centred = feats - self.means[y]
        cov = centred.T @ centred / len(feats)
        cov = (1 - shrink) * cov + shrink * np.trace(cov) / d * np.eye(d)
        self.prec = np.linalg.pinv(cov)
        return self

    def score(self, feats: np.ndarray) -> np.ndarray:
        d2 = []
        for mu in self.means:
            diff = feats - mu
            d2.append(np.einsum("ij,jk,ik->i", diff, self.prec, diff))
        return np.min(d2, axis=0)

    def calibrate(self, id_feats: np.ndarray, quantile: float = 0.95):
        """Flag anything beyond the given quantile of held-out in-distribution scores (~5% FPR)."""
        self.threshold = float(np.quantile(self.score(id_feats), quantile))
        return self

    def state(self) -> dict:
        return {"means": torch.tensor(self.means), "prec": torch.tensor(self.prec, dtype=torch.float32),
                "threshold": float(self.threshold)}

    @classmethod
    def from_state(cls, s: dict):
        o = cls()
        o.means, o.prec, o.threshold = s["means"].numpy(), s["prec"].numpy().astype(np.float64), s["threshold"]
        return o


def uncertainty_warnings(conf: float, ent: float, n_classes: int, epistemic: float | None, ood_flag: bool,
                         threshold: float) -> list[str]:
    w = []
    if conf < threshold:
        w.append(f"Low confidence ({conf:.0%} < {threshold:.0%}): treat this prediction as unreliable.")
    if ent > 0.6 * np.log(n_classes):
        w.append("High predictive entropy: the model is torn between several classes.")
    if epistemic is not None and epistemic > 0.05:
        w.append("High model (epistemic) uncertainty across MC-dropout samples.")
    if ood_flag:
        w.append("Possible out-of-distribution image: it looks unlike the data this model was trained on; "
                 "the prediction may be meaningless.")
    return w
