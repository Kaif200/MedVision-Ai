"""Department report templates. Templates are plain JSON so a department can configure them without code:
put ``*.json`` files in ``data/report_templates/`` (they override / extend the built-in ones by ``name``).

Schema:  {name, modality: "CT"|"MR"|"any", sections: [{key, title, kind}], technique: str, prompts: {section_key: "text"}}
kind: "text" (free text), "history" (generated from linked history), "ai" (AI observations), "impression".
Placeholders such as "[to be completed]" are deliberately NOT pre-filled with normal findings: a draft must never assert
anything that nobody has looked at, so un-assessed items stay visibly open and block sign-off until resolved.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import DATA_DIR

PLACEHOLDER = "[to be completed by radiologist]"

BUILTIN = [
    {
        "name": "brain_mri_standard", "modality": "MR",
        "technique": "MRI brain; sequences as available in the series provided ({series}). {n} images, slice thickness {thickness}.",
        "sections": [
            {"key": "clinical_history", "title": "Clinical history", "kind": "history"},
            {"key": "comparison", "title": "Comparison", "kind": "history"},
            {"key": "technique", "title": "Technique", "kind": "text"},
            {"key": "findings", "title": "Findings", "kind": "ai"},
            {"key": "impression", "title": "Impression", "kind": "impression"},
        ],
        "prompts": {"findings_open": ["Brain parenchyma and signal abnormality", "Ventricles and extra-axial spaces", "Posterior fossa and brainstem",
                                       "Sella, orbits, skull base and visualised sinuses"]},
    },
    {
        "name": "brain_ct_standard", "modality": "CT",
        "technique": "Non-contrast / as available CT brain ({series}). {n} images, slice thickness {thickness}.",
        "sections": [
            {"key": "clinical_history", "title": "Clinical history", "kind": "history"},
            {"key": "comparison", "title": "Comparison", "kind": "history"},
            {"key": "technique", "title": "Technique", "kind": "text"},
            {"key": "findings", "title": "Findings", "kind": "ai"},
            {"key": "impression", "title": "Impression", "kind": "impression"},
        ],
        "prompts": {"findings_open": ["Haemorrhage (intra-/extra-axial)", "Infarct / grey-white differentiation", "Mass effect and midline shift",
                                       "Ventricles and basal cisterns", "Skull, scalp and visualised sinuses"]},
    },
]


def _validate(t: dict) -> dict:
    for k in ("name", "sections"):
        if k not in t:
            raise ValueError(f"template missing '{k}'")
    for s in t["sections"]:
        if not {"key", "title", "kind"} <= set(s):
            raise ValueError(f"template '{t['name']}': section needs key/title/kind")
        if s["kind"] not in ("text", "history", "ai", "impression"):
            raise ValueError(f"template '{t['name']}': unknown section kind '{s['kind']}'")
    t.setdefault("modality", "any")
    t.setdefault("technique", "")
    t.setdefault("prompts", {})
    return t


def list_templates() -> dict[str, dict]:
    out = {t["name"]: _validate(dict(t)) for t in BUILTIN}
    d = DATA_DIR / "report_templates"
    if d.exists():
        for f in sorted(d.glob("*.json")):
            try:
                t = _validate(json.loads(f.read_text(encoding="utf-8")))
                out[t["name"]] = t
            except Exception as e:  # a broken department template must not take the system down
                out[f"INVALID:{f.name}"] = dict(name=f"INVALID:{f.name}", error=str(e), sections=[], modality="any")
    return out


def get_template(name: str | None, modality: str) -> dict:
    ts = {k: v for k, v in list_templates().items() if not k.startswith("INVALID")}
    if name:
        if name not in ts:
            raise KeyError(f"Unknown template '{name}'. Available: {sorted(ts)}")
        return ts[name]
    for t in ts.values():
        if t.get("modality") == modality:
            return t
    return next(iter(ts.values()))
