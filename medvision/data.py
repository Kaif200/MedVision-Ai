"""Dataset loading, caching, leakage-safe splitting, class balancing and torch datasets."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import DATA_DIR, task_cfg
from .preprocess import get_transforms, preprocess_uint8

SPLITS = ("train", "val", "test")


@dataclass
class SplitData:
    X: np.ndarray                    # uint8 (N,H,W,3), already preprocessed
    y: np.ndarray                    # int64 (N,)
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)  # optional per-image metadata (patient_id, ...)


@dataclass
class TaskData:
    task: str
    size: int
    train: SplitData
    val: SplitData
    test: SplitData
    classes: list[str]
    split_note: str = ""

    def split(self, name: str) -> SplitData:
        return getattr(self, name)


# ------------------------------------------------------------------ helpers
def _to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 3:  # (N,H,W) grayscale
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return arr.astype(np.uint8)


def _preprocess_all(X: np.ndarray, task: str, size: int) -> np.ndarray:
    return np.stack([preprocess_uint8(x, task, size) for x in X])


def _load_medmnist(flag: str, split: str, size: int, label_map: dict | None, extra: dict | None = None):
    import medmnist
    from medmnist import INFO
    cls = getattr(medmnist, INFO[flag]["python_class"])
    root = DATA_DIR / "medmnist"
    root.mkdir(parents=True, exist_ok=True)
    ds = cls(split=split, download=True, size=size, root=str(root))
    X = _to_rgb_uint8(ds.imgs)
    y = ds.labels
    return X, y, ds


def _load_synthetic(split: str, size: int, n: int = 480):
    """Tiny synthetic task (bright disc vs. noise) used ONLY by the automated tests / smoke checks."""
    rng = np.random.default_rng({"train": 0, "val": 1, "test": 2}[split])
    X = rng.integers(20, 90, (n, size, size), dtype=np.uint8)
    y = np.arange(n) % 2
    yy, xx = np.mgrid[:size, :size]
    for i in np.where(y == 1)[0]:
        cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
        X[i][(yy - cy) ** 2 + (xx - cx) ** 2 < (size // 6) ** 2] += 120
    return _to_rgb_uint8(X), y.astype(np.int64)


# ------------------------------------------------------------------ folder datasets
def _scan_folder(root: Path, class_names: list[str], patient_regex: str | None):
    rows = []
    for ci, cname in enumerate(class_names):
        for p in sorted((root).glob(f"{cname}/*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                pid = None
                if patient_regex:
                    m = re.search(patient_regex, p.name)
                    pid = m.group(1) if m else None
                rows.append((str(p), ci, pid or p.stem))
    return pd.DataFrame(rows, columns=["path", "label", "patient_id"])


def _read_folder_images(df: pd.DataFrame, size: int) -> np.ndarray:
    out = []
    for p in df["path"]:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_CUBIC
        out.append(cv2.resize(im, (size, size), interpolation=interp))
    return np.stack(out)


def patient_level_split(df: pd.DataFrame, val_frac: float, seed: int):
    """Split so that no patient (group) appears in both partitions -> prevents leakage."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr, va = next(gss.split(df, df["label"], groups=df["patient_id"]))
    assert set(df.iloc[tr]["patient_id"]).isdisjoint(set(df.iloc[va]["patient_id"]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)


def folder_root(task: str) -> Path:
    return DATA_DIR / task_cfg(task)["folder"]


def folder_available(task: str) -> bool:
    cfg = task_cfg(task)
    root = folder_root(task)
    return all((root / "Training" / c).is_dir() for c in cfg["folder_class_names"]) and \
           all((root / "Testing" / c).is_dir() for c in cfg["folder_class_names"])


# ------------------------------------------------------------------ main entry
def load_task_data(task: str, size: int = 64, seed: int = 42, val_frac: float = 0.15,
                   max_train: int | None = None, use_cache: bool = True) -> TaskData:
    """Load, preprocess and split a task's dataset. The split is deterministic, so every model sees
    exactly the same train/val/test images."""
    cfg = task_cfg(task)
    cache = DATA_DIR / "cache" / f"{task}_{size}_{seed}.npz"
    if use_cache and cache.exists() and max_train is None:
        z = np.load(cache, allow_pickle=True)
        parts = {s: SplitData(z[f"X_{s}"], z[f"y_{s}"], pd.DataFrame(z[f"meta_{s}"].item())) for s in SPLITS}
        return TaskData(task, size, classes=cfg["classes"], split_note=str(z["note"]), **parts)

    lm = cfg.get("label_map")
    meta = {s: pd.DataFrame() for s in SPLITS}
    if cfg["source"] == "medmnist":
        raw = {s: _load_medmnist(cfg["flag"], s, size, lm) for s in SPLITS}
        arrays = {}
        for s, (X, y, _) in raw.items():
            y = np.asarray(y).reshape(-1).astype(np.int64)
            if lm:
                y = np.vectorize(lm.get)(y).astype(np.int64)
            arrays[s] = (X, y)
        note = ("Official MedMNIST train/val/test split. MedMNIST does not expose patient identifiers, "
                "so patient-level separation cannot be verified for this source.")
    elif cfg["source"] == "synthetic":
        arrays = {s: _load_synthetic(s, size) for s in SPLITS}
        note = "Synthetic data for automated tests only."
    elif cfg["source"] == "folder":
        if not folder_available(task):
            raise FileNotFoundError(
                f"Dataset for '{task}' not found in {folder_root(task)}. Run: "
                f"python scripts/download_data.py --task {task}  (needs Kaggle credentials) or place the "
                f"Kaggle ImageFolder layout Training/<class>, Testing/<class> there.")
        root = folder_root(task)
        names = cfg["folder_class_names"]
        full = _scan_folder(root / "Training", names, cfg.get("patient_regex"))
        test_df = _scan_folder(root / "Testing", names, cfg.get("patient_regex"))
        tr_df, va_df = patient_level_split(full, val_frac, seed)
        arrays, meta = {}, {}
        for s, df in (("train", tr_df), ("val", va_df), ("test", test_df)):
            arrays[s] = (_read_folder_images(df, size), df["label"].values.astype(np.int64))
            meta[s] = df[["patient_id"]].copy()
        has_pid = bool(cfg.get("patient_regex"))
        note = ("Official Training/Testing folders; validation carved from Training with a "
                + ("patient-level (GroupShuffleSplit) split." if has_pid else
                   "group split on file id (dataset ships no patient ids; slices of one patient may "
                   "straddle splits - a documented limitation)."))
    else:
        raise ValueError(cfg["source"])

    parts = {}
    for s in SPLITS:
        X, y = arrays[s]
        if s == "train" and max_train and len(X) > max_train:
            idx = np.random.default_rng(seed).choice(len(X), max_train, replace=False)
            X, y = X[idx], y[idx]
        X = _preprocess_all(X, task, size)
        m = meta[s].iloc[: len(X)] if len(meta[s]) else pd.DataFrame()
        parts[s] = SplitData(X, y, m)

    # Leakage guard: drop byte-identical images from train/val that also occur in a held-out split.
    hs = lambda sd: {hash(x.tobytes()) for x in sd.X}
    removed = {}
    for s, others in (("val", ("test",)), ("train", ("val", "test"))):
        held = set().union(*(hs(parts[o]) for o in others))
        keep = np.array([hash(x.tobytes()) not in held for x in parts[s].X])
        if not keep.all():
            removed[s] = int((~keep).sum())
            m = parts[s].meta.iloc[np.where(keep)[0]] if len(parts[s].meta) else parts[s].meta
            parts[s] = SplitData(parts[s].X[keep], parts[s].y[keep], m.reset_index(drop=True))
    if removed:
        note += f" Removed duplicate images that also appear in held-out splits: {removed}."

    if max_train is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, note=note, **{f"X_{s}": parts[s].X for s in SPLITS},
                            **{f"y_{s}": parts[s].y for s in SPLITS},
                            **{f"meta_{s}": np.array(parts[s].meta.to_dict("list"), dtype=object) for s in SPLITS})
    return TaskData(task, size, classes=cfg["classes"], split_note=note, **parts)


def verify_no_leakage(td: TaskData) -> dict:
    """Checks: (1) patient ids disjoint across splits when available, (2) no byte-identical image
    shared between train and test/val."""
    report = {"patient_overlap": None, "duplicate_images_train_vs_test": 0, "duplicate_images_train_vs_val": 0}
    if all("patient_id" in td.split(s).meta for s in SPLITS):
        p = {s: set(td.split(s).meta["patient_id"]) for s in SPLITS}
        report["patient_overlap"] = len((p["train"] & p["test"]) | (p["train"] & p["val"]) | (p["val"] & p["test"]))
    h = lambda X: {hash(x.tobytes()) for x in X}
    tr = h(td.train.X)
    report["duplicate_images_train_vs_test"] = len(tr & h(td.test.X))
    report["duplicate_images_train_vs_val"] = len(tr & h(td.val.X))
    return report


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


# ------------------------------------------------------------------ torch dataset
class ImageDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, task: str, train: bool):
        self.X, self.y = X, y
        self.tf = get_transforms(task, train)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.tf(image=self.X[i])["image"], int(self.y[i])


def make_loader(sd: SplitData, task: str, train: bool, batch_size: int = 64, balance: bool = True,
                num_workers: int = 0, seed: int = 0) -> DataLoader:
    ds = ImageDataset(sd.X, sd.y, task, train)
    if train and balance:
        cw = class_weights(sd.y, int(sd.y.max()) + 1).numpy()
        sampler = WeightedRandomSampler(cw[sd.y], num_samples=len(sd.y), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers)
