"""Model zoo: a custom CNN plus transfer-learning backbones (timm) behind one interface.

Every model exposes ``forward_features`` / ``forward_head(x, pre_logits=...)`` so that feature-based
uncertainty / OOD code and Grad-CAM work identically across architectures.
"""
from __future__ import annotations

import logging

import timm
import torch
import torch.nn as nn

from .config import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

log = logging.getLogger(__name__)

TIMM_IDS = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "densenet121": "densenet121",
    "mobilenet_v2": "mobilenetv2_100",
    "vit_tiny": "vit_tiny_patch16_224",
}


class CustomCNN(nn.Module):
    """Conv -> BN -> ReLU blocks, max-pooling, dropout, fully connected layers, softmax (in loss)."""

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256), drop: float = 0.3):
        super().__init__()
        blocks, c_in = [], 3
        for w in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=False),
                nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=False),
                nn.MaxPool2d(2), nn.Dropout2d(0.1)))
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc1 = nn.Linear(c_in * 4, 256)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(256, num_classes)
        self.num_features = 256

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, x, pre_logits: bool = False):
        x = self.pool(x).flatten(1)
        x = self.drop(torch.relu(self.fc1(x)))
        return x if pre_logits else self.fc2(x)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class BiomedCLIPProbe(nn.Module):
    """Frozen open-source BiomedCLIP vision tower (Microsoft, ViT-B/16 pre-trained on 15M biomedical
    image-text pairs) + a trainable linear head. Inputs are in the pipeline's ImageNet-normalised format; they
    are re-normalised with CLIP statistics and bicubically resized to 224 inside the module. Only the head is
    checkpointed - the backbone is re-loaded from the open_clip / Hugging Face cache."""

    HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

    def __init__(self, num_classes: int, drop: float = 0.2):
        super().__init__()
        import open_clip
        full, _, _ = open_clip.create_model_and_transforms(self.HUB)
        self.trunk = full.visual.trunk.eval()
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(self.trunk.num_features, num_classes)
        self.num_features = self.trunk.num_features
        self.register_buffer("_im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_cl_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_cl_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk.eval()  # backbone stays frozen / in eval mode (no dropout, no drop-path)
        return self

    def _prep(self, x):
        x = x * self._im_std + self._im_mean
        x = nn.functional.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        return (x - self._cl_mean) / self._cl_std

    def forward_features(self, x):
        return self.trunk.forward_features(self._prep(x))

    def forward_head(self, t, pre_logits: bool = False):
        f = self.trunk.forward_head(t, pre_logits=True)
        return f if pre_logits else self.head(self.drop(f))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def state_dict(self, *a, **k):  # head only
        return {kk: v for kk, v in super().state_dict(*a, **k).items() if not kk.startswith("trunk.")}

    def load_state_dict(self, sd, strict=True):
        return super().load_state_dict(sd, strict=False)


def build_model(name: str, num_classes: int, img_size: int = 64, pretrained: bool = True,
                drop: float = 0.2) -> nn.Module:
    if name == "biomedclip":
        return BiomedCLIPProbe(num_classes, drop)
    name = name.removesuffix("_adv")  # adversarially fine-tuned variants share the base architecture
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name not in TIMM_IDS:
        raise KeyError(f"Unknown model '{name}'. Available: custom_cnn, {list(TIMM_IDS)}")
    kw = dict(num_classes=num_classes, drop_rate=drop)
    if name == "vit_tiny":
        kw["img_size"] = img_size
    try:
        return timm.create_model(TIMM_IDS[name], pretrained=pretrained, **kw)
    except Exception as e:  # offline: fall back to random init but say so loudly
        if not pretrained:
            raise
        log.warning("Pretrained weights for %s unavailable (%s); using random init.", name, e)
        return timm.create_model(TIMM_IDS[name], pretrained=False, **kw)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last spatial feature layer used by Grad-CAM for each architecture."""
    name = "vit_tiny" if name == "biomedclip" else name.removesuffix("_adv")
    if name == "vit_tiny" and hasattr(model, "trunk"):
        return model.trunk.blocks[-1].norm1
    return {
        "custom_cnn": lambda: model.features[-1][5],  # last ReLU of final block (pre-pool, pre-dropout)
        "resnet50": lambda: model.layer4,
        "densenet121": lambda: model.features.norm5,
        "efficientnet_b0": lambda: model.bn2,
        "mobilenet_v2": lambda: model.bn2,
        "vit_tiny": lambda: model.blocks[-1].norm1,
    }[name]()


def enable_mc_dropout(model: nn.Module) -> None:
    """Put the model in eval mode but keep dropout layers stochastic (BatchNorm stays frozen)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)) or m.__class__.__name__ in ("Dropout", "DropPath"):
            m.train()
