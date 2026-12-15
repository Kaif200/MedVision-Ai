"""Central configuration: paths, task registry and shared constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MEDVISION_HOME", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RUNS_DIR = Path(os.environ.get("MEDVISION_RUNS", ROOT / "runs"))
UPLOAD_DIR = Path(os.environ.get("MEDVISION_UPLOADS", DATA_DIR / "uploads"))
DB_URL = os.environ.get("MEDVISION_DB", f"sqlite:///{(DATA_DIR / 'medvision.db').as_posix()}")
DEFAULT_IMG_SIZE = int(os.environ.get("MEDVISION_IMG_SIZE", 64))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

MODEL_NAMES = ["custom_cnn", "resnet50", "efficientnet_b0", "densenet121", "mobilenet_v2", "vit_tiny",
               "biomedclip", "mobilenet_v2_adv"]
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNetB0",
    "densenet121": "DenseNet121",
    "mobilenet_v2": "MobileNetV2",
    "vit_tiny": "ViT-Tiny",
    "biomedclip": "BiomedCLIP probe",
    "mobilenet_v2_adv": "MobileNetV2 (adv. trained)",
}

DISCLAIMER = (
    "MedVision AI is a clinical decision-support RESEARCH PROTOTYPE. It is not a medical device, "
    "has not been clinically validated and must not be used for diagnosis or treatment decisions. "
    "Highlighted regions are model explanations (which pixels influenced the model's output), "
    "NOT confirmed disease locations. All outputs must be reviewed by a qualified clinician."
)

LOW_CONFIDENCE_THRESHOLD = 0.70

# --------------------------------------------------------------------------------------
# Task registry. Each task = one imaging problem with its own dataset and its own models.
#  source "medmnist": downloaded automatically (MedMNIST v2, derived from public datasets)
#  source "folder"  : ImageFolder layout under data/<task>/{Training,Testing}/<class>/*.jpg
# label_map collapses original labels into the task's classes.
# aug: augmentations judged medically appropriate for the modality.
# --------------------------------------------------------------------------------------
TASKS: dict[str, dict] = {
    "chest_xray": dict(
        title="Chest X-Ray (Pneumonia)",
        source="medmnist", flag="pneumoniamnist",
        origin="Pediatric chest X-rays, Guangzhou (Kermany et al.) via MedMNIST v2",
        classes=["Normal", "Pneumonia"], positive_class=1,
        grayscale=True, denoise=True, clahe=True,
        # Horizontal flips are avoided for chest X-rays (cardiac silhouette side carries meaning).
        aug=dict(hflip=False, vflip=False, rotate=10, scale=0.1, brightness=0.15),
        external=dict(flag="chestmnist", name="NIH ChestX-ray14 (Pneumonia vs No Finding)"),
    ),
    "skin_lesion": dict(
        title="Skin Lesion (Benign / Malignant)",
        source="medmnist", flag="dermamnist",
        origin="HAM10000 dermatoscopic images (ISIC archive) via MedMNIST v2",
        # DermaMNIST classes: 0 akiec, 1 bcc, 2 bkl, 3 df, 4 mel, 5 nv, 6 vasc
        classes=["Benign", "Malignant"], positive_class=1,
        label_map={0: 1, 1: 1, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0},
        grayscale=False, denoise=False, clahe=False,
        aug=dict(hflip=True, vflip=True, rotate=180, scale=0.15, brightness=0.2),
    ),
    "skin_lesion_7": dict(
        title="Skin Lesion (7 diagnoses)",
        source="medmnist", flag="dermamnist",
        origin="HAM10000 dermatoscopic images (ISIC archive) via MedMNIST v2 - all 7 diagnostic categories",
        classes=["Actinic keratosis / Bowen", "Basal cell carcinoma", "Benign keratosis", "Dermatofibroma",
                 "Melanoma", "Melanocytic nevus", "Vascular lesion"], positive_class=None,
        grayscale=False, denoise=False, clahe=False,
        aug=dict(hflip=True, vflip=True, rotate=180, scale=0.15, brightness=0.2),
    ),
    "retina_dr": dict(
        title="Retinal Fundus (Diabetic Retinopathy)",
        source="medmnist", flag="retinamnist",
        origin="DeepDRiD fundus images via MedMNIST v2 (5-level DR grade collapsed to binary)",
        classes=["No DR", "DR"], positive_class=1,
        label_map={0: 0, 1: 1, 2: 1, 3: 1, 4: 1},
        grayscale=False, denoise=False, clahe=True,
        aug=dict(hflip=True, vflip=True, rotate=30, scale=0.1, brightness=0.15),
    ),
    "brain_mri": dict(
        title="Brain MRI (Tumor Type)",
        source="folder", folder="brain_mri",
        kaggle="masoudnickparvar/brain-tumor-mri-dataset",
        origin="Kaggle Brain Tumor MRI Dataset (Figshare + SARTAJ + Br35H)",
        classes=["Glioma", "Meningioma", "No Tumor", "Pituitary"], positive_class=None,
        folder_class_names=["glioma", "meningioma", "notumor", "pituitary"],
        patient_regex=None,  # dataset ships no patient ids -> documented limitation
        grayscale=True, denoise=True, clahe=True,
        # Stronger geometric augmentation: slices differ in orientation/zoom/crop between classes, which
        # lets models learn view shortcuts instead of tumour appearance.
        aug=dict(hflip=True, vflip=False, rotate=20, scale=0.25, brightness=0.2),
    ),
}


def task_cfg(task: str) -> dict:
    if task not in TASKS:
        raise KeyError(f"Unknown task '{task}'. Available: {list(TASKS)}")
    return TASKS[task]


def run_dir(task: str, model: str) -> Path:
    return RUNS_DIR / task / model


def ensure_dirs() -> None:
    for d in (DATA_DIR, RUNS_DIR, UPLOAD_DIR):
        d.mkdir(parents=True, exist_ok=True)
