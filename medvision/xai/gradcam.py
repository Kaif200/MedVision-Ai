"""Grad-CAM and Grad-CAM++ implemented from scratch for CNNs and Vision Transformers."""
from __future__ import annotations

import cv2
import numpy as np
import torch


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module, vit_grid: int | None = None):
        self.model, self.layer, self.vit_grid = model, layer, vit_grid
        self._act = None
        self._h = layer.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self._act = out

    def close(self):
        self._h.remove()

    def _as_maps(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 3:  # ViT tokens (B, 1+N, C) -> (B, C, g, g)
            g = self.vit_grid or int(round((t.shape[1] - 1) ** 0.5))
            t = t[:, 1:1 + g * g, :].transpose(1, 2).reshape(t.shape[0], -1, g, g)
        return t

    def __call__(self, x: torch.Tensor, class_idx: int | None = None, plus: bool = False):
        """Returns (heatmap in [0,1] at input resolution, class_idx, probability)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, -1)
            if class_idx is None:
                class_idx = int(probs[0].argmax())
            score = logits[0, class_idx]
            act = self._act
            grads = torch.autograd.grad(score, act, retain_graph=False)[0]
        A, G = self._as_maps(act.detach()), self._as_maps(grads)
        if plus:  # Grad-CAM++ (Chattopadhay et al. 2018), closed-form with exponential score
            g2, g3 = G ** 2, G ** 3
            denom = 2 * g2 + A.sum((2, 3), keepdim=True) * g3
            alpha = torch.where(denom != 0, g2 / (denom + 1e-9), torch.zeros_like(denom))
            w = (alpha * torch.relu(G)).sum((2, 3), keepdim=True)
        else:  # Grad-CAM (Selvaraju et al. 2017): global-average-pooled gradients
            w = G.mean((2, 3), keepdim=True)
        cam = torch.relu((w * A).sum(1))[0].numpy()
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]), interpolation=cv2.INTER_CUBIC)
        cam = np.clip(cam, 0, None)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.astype(np.float32), class_idx, float(probs[0, class_idx].detach())


def overlay_heatmap(img_rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45, out_size: int = 256) -> np.ndarray:
    """Blend a [0,1] heatmap (JET) over an RGB uint8 image; both resized to out_size."""
    base = cv2.resize(img_rgb, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    h = cv2.resize(heat.astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    col = cv2.applyColorMap((np.clip(h, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    col = cv2.cvtColor(col, cv2.COLOR_BGR2RGB)
    return (base * (1 - alpha) + col * alpha).astype(np.uint8)


def colorize(heat: np.ndarray, out_size: int = 256) -> np.ndarray:
    h = cv2.resize(heat.astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    col = cv2.applyColorMap((np.clip(h, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(col, cv2.COLOR_BGR2RGB)
