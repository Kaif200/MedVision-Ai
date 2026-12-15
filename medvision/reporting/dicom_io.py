"""DICOM ingestion for brain CT / MRI studies (pydicom, offline).

* ``load_study`` accepts a folder, a .zip, or in-memory ``(name, bytes)`` pairs and groups instances by series
* pixel data -> 8-bit with modality-appropriate windowing (CT: HU brain window; MR: robust percentile scaling)
* patient / study metadata is read from the headers, free-text patient names are masked for display
* ``write_synthetic_series`` creates valid DICOM files so the pipeline can be demonstrated and tested without patient data
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

CT_UID = "1.2.840.10008.5.1.4.1.1.2"
MR_UID = "1.2.840.10008.5.1.4.1.1.4"
SUPPORTED_MODALITIES = {"CT", "MR"}


class DicomError(ValueError):
    pass


@dataclass
class Series:
    uid: str
    modality: str
    description: str
    instances: list = field(default_factory=list)  # pydicom datasets sorted by position

    @property
    def n(self) -> int:
        return len(self.instances)


@dataclass
class Study:
    study_uid: str
    patient_id: str
    patient_name_masked: str
    patient_age: str
    patient_sex: str
    study_date: str | None
    description: str
    modality: str
    series: list[Series]
    source_files: int
    skipped: int = 0

    def main_series(self) -> Series:
        """Largest series, preferring axial-looking descriptions."""
        def score(s: Series):
            ax = 1 if re.search(r"ax|t1|t2|flair|dwi|brain|head", s.description, re.I) else 0
            return (ax, s.n)
        return max(self.series, key=score)

    def meta(self) -> dict:
        return dict(study_uid=self.study_uid, patient_id=self.patient_id, patient=self.patient_name_masked, age=self.patient_age,
                    sex=self.patient_sex, study_date=self.study_date, description=self.description, modality=self.modality,
                    series=[dict(uid=s.uid, description=s.description, n=s.n) for s in self.series])


def _mask(name: str) -> str:
    parts = [p for p in re.split(r"[\^ ]+", str(name)) if p]
    return " ".join(p[0] + "*" * (len(p) - 1) for p in parts) or "Unknown"


def _fmt_date(d: str | None) -> str | None:
    if d and re.fullmatch(r"\d{8}", str(d)):
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return d or None


def _iter_inputs(source):
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    yield f.name, f.read_bytes()
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if not n.endswith("/"):
                        yield n, z.read(n)
        else:
            yield p.name, p.read_bytes()
    else:
        for name, data in source:
            if str(name).lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    for n in z.namelist():
                        if not n.endswith("/"):
                            yield n, z.read(n)
            else:
                yield name, data


def load_study(source, max_files: int = 3000) -> Study:
    """Parse DICOM instances into one study. Non-DICOM and non CT/MR files are skipped and counted."""
    by_series: dict[str, list] = {}
    skipped = n_files = 0
    for name, data in _iter_inputs(source):
        n_files += 1
        if n_files > max_files:
            raise DicomError(f"More than {max_files} files in one upload.")
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=False)
            _ = ds.pixel_array  # validates the pixel data decodes
        except Exception:
            skipped += 1
            continue
        if str(getattr(ds, "Modality", "")) not in SUPPORTED_MODALITIES:
            skipped += 1
            continue
        by_series.setdefault(str(ds.SeriesInstanceUID), []).append(ds)
    if not by_series:
        raise DicomError("No readable CT/MR DICOM images found (uploaded files were not DICOM, had no pixel data, or another modality).")
    series = []
    for uid, inst in by_series.items():
        inst.sort(key=_position_key)
        series.append(Series(uid, str(inst[0].Modality), str(getattr(inst[0], "SeriesDescription", "")), inst))
    first = series[0].instances[0]
    uids = {str(s.instances[0].StudyInstanceUID) for s in series}
    if len(uids) > 1:
        raise DicomError("The upload contains more than one study (different StudyInstanceUID); upload one study at a time.")
    modalities = {s.modality for s in series}
    return Study(study_uid=str(first.StudyInstanceUID), patient_id=str(getattr(first, "PatientID", "")),
                 patient_name_masked=_mask(getattr(first, "PatientName", "")), patient_age=str(getattr(first, "PatientAge", "")),
                 patient_sex=str(getattr(first, "PatientSex", "")), study_date=_fmt_date(getattr(first, "StudyDate", None)),
                 description=str(getattr(first, "StudyDescription", "")), modality=("MR" if "MR" in modalities and len(modalities) == 1 else
                                                                                    "CT" if modalities == {"CT"} else "/".join(sorted(modalities))),
                 series=series, source_files=n_files, skipped=skipped)


def _position_key(ds):
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is not None and len(ipp) == 3:
        return float(ipp[2])
    return float(getattr(ds, "InstanceNumber", 0) or 0)


def to_uint8(ds, window: tuple[float, float] | None = None) -> np.ndarray:
    """Slice -> (H, W, 3) uint8. CT: apply rescale slope/intercept and a brain window (default level 40 / width 80 HU);
    MR: 1st-99th percentile scaling. MONOCHROME1 is inverted."""
    a = ds.pixel_array.astype(np.float32)
    if a.ndim == 3 and a.shape[-1] in (3, 4):  # RGB secondary capture
        a = a[..., :3].mean(-1)
    modality = str(ds.Modality)
    if modality == "CT":
        a = a * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)
        if window is None:
            wc, ww = getattr(ds, "WindowCenter", None), getattr(ds, "WindowWidth", None)
            wc = float(wc[0] if isinstance(wc, pydicom.multival.MultiValue) else wc) if wc is not None else 40.0
            ww = float(ww[0] if isinstance(ww, pydicom.multival.MultiValue) else ww) if ww is not None else 80.0
            window = (wc, ww if ww > 1 else 80.0)
        lo, hi = window[0] - window[1] / 2, window[0] + window[1] / 2
    else:
        lo, hi = np.percentile(a, [1, 99])
        if hi <= lo:
            lo, hi = float(a.min()), float(a.max()) + 1e-6
    out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        out = 1 - out
    g = (out * 255).astype(np.uint8)
    return np.stack([g] * 3, -1)


def select_slices(series: Series, k: int = 9) -> list[int]:
    """Evenly spaced indices through the central 70 % of the stack (skull base / vertex slices carry little parenchyma)."""
    n = series.n
    if n <= k:
        return list(range(n))
    lo, hi = int(n * 0.15), int(n * 0.85)
    return sorted({int(round(x)) for x in np.linspace(lo, max(lo, hi - 1), k)})


def slice_thickness(series: Series) -> float | None:
    v = getattr(series.instances[0], "SliceThickness", None)
    return float(v) if v not in (None, "") else None


def pixel_spacing(series: Series) -> tuple[float, float] | None:
    v = getattr(series.instances[0], "PixelSpacing", None)
    return (float(v[0]), float(v[1])) if v is not None else None


# ------------------------------------------------------------------------------------------ synthetic data
def write_synthetic_series(images: list[np.ndarray], out_dir: str | Path | None, modality: str = "MR", patient_id: str = "SYN0001",
                           patient_name: str = "Test^Patient", age: str = "058Y", sex: str = "M", study_date: str = "20250115",
                           series_description: str = "AX T1 POST", study_description: str = "MRI BRAIN",
                           study_uid: str | None = None) -> list[tuple[str, bytes]]:
    """Create valid single-frame DICOM instances from uint8 (H, W[, 3]) arrays. Returns [(filename, bytes)] and, if
    ``out_dir`` is given, writes them to disk. Data are SYNTHETIC: for demos / tests only."""
    study_uid = study_uid or generate_uid()
    series_uid = generate_uid()
    out = []
    for i, im in enumerate(images):
        g = im if im.ndim == 2 else im[..., :3].mean(-1)
        g = g.astype(np.float32)
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CT_UID if modality == "CT" else MR_UID
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.PatientName, ds.PatientID, ds.PatientAge, ds.PatientSex = patient_name, patient_id, age, sex
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
        ds.StudyDate, ds.StudyDescription, ds.SeriesDescription = study_date, study_description, series_description
        ds.Modality, ds.InstanceNumber = modality, i + 1
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 5.0]
        ds.PixelSpacing, ds.SliceThickness = [0.9, 0.9], 5.0
        ds.Rows, ds.Columns = g.shape
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        if modality == "CT":  # map 0..255 -> roughly 0..80 HU (brain window) so windowing is exercised
            ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
            ds.PixelData = (1024 + g / 255.0 * 80.0).astype(np.uint16).tobytes()
        else:
            ds.PixelData = (g / 255.0 * 4000).astype(np.uint16).tobytes()
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True) if hasattr(ds, "save_as") else None
        name = f"{modality}_{i + 1:03d}.dcm"
        out.append((name, buf.getvalue()))
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / name).write_bytes(buf.getvalue())
    return out
