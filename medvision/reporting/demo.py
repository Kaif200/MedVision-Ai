"""SYNTHETIC demo studies and histories for the reporting workflow (no real patient data).
MR studies are built from public brain-tumour preview PNGs (one image repeated with mild intensity variation to make a pseudo-series);
CT studies are noise-textured placeholders and exist only to exercise the CT code path (there is no CT image model)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..config import DATA_DIR
from .dicom_io import write_synthetic_series

PREV = DATA_DIR / "previews" / "brain_kaggle_nickparvar"

HISTORY_DEMO = {
    "referral_2025-01-10.txt": (
        "Patient ID: P123\nReferral dated 10/01/2025\nReferred by: Dr. A. Rao, Neurology.\n"
        "Clinical question: 58 year old man with persistent headache and two episodes of seizure over 3 weeks. Known hypertension. "
        "No history of head injury. Please evaluate for intracranial mass lesion."),
    "prior_mri_2024-03-12.txt": (
        "Patient ID: P123\nMRI BRAIN  Date: 12 Mar 2024\nTechnique: T1, T2, FLAIR.\n"
        "Findings: Small extra-axial lesion along the right frontal convexity measuring 1.2 x 0.9 cm, likely meningioma. No midline shift. "
        "No hydrocephalus. No acute infarct.\nImpression: Right frontal meningioma, follow-up advised."),
    "discharge_2023-11-02.txt": (
        "Patient ID: P123\nDischarge summary 02/11/2023\nAdmitted with hypertensive urgency and headache. On aspirin. "
        "No loss of consciousness. Diabetes mellitus type 2."),
    "other_patient_note.txt": "Patient ID: P999\nClinic note 05/05/2024. Known glioma. Seizures controlled.",
}


def demo_history() -> list[tuple[str, str]]:
    return list(HISTORY_DEMO.items())


def _load(cls: str, k: int) -> list[np.ndarray]:
    files = sorted((PREV / cls).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No preview images in {PREV / cls}; run scripts/export_previews first.")
    im = np.array(Image.open(files[k % len(files)]).convert("L"))
    return [np.clip(im.astype(np.float32) * (0.92 + 0.016 * i), 0, 255).astype(np.uint8) for i in range(12)]


def demo_mr(cls: str = "meningioma", patient_id: str = "P123", k: int = 0, series_description: str = "AX T1 POST GAD") -> list[tuple[str, bytes]]:
    return write_synthetic_series(_load(cls, k), None, "MR", patient_id=patient_id, patient_name="Demo^Patient", series_description=series_description,
                                  study_description="MRI BRAIN (SYNTHETIC DEMO)")


def demo_ct(patient_id: str = "P123") -> list[tuple[str, bytes]]:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:256, :256]
    disc = (((yy - 128) ** 2 + (xx - 128) ** 2) < 100 ** 2).astype(np.float32)
    ims = [np.clip(110 * disc + rng.normal(0, 6, (256, 256)), 0, 255).astype(np.uint8) for _ in range(12)]
    return write_synthetic_series(ims, None, "CT", patient_id=patient_id, patient_name="Demo^Patient", series_description="HEAD AXIAL 5mm",
                                  study_description="CT BRAIN (SYNTHETIC PLACEHOLDER)")
