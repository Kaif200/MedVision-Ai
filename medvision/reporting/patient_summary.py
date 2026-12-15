"""Optional plain-language summary for the patient. Template-based (no generative model => no invented content).
Only built from the SIGNED report's accepted segments; always labelled as a simplification, not the report."""
from __future__ import annotations

import re

from .nlp import extract_mentions

GLOSS = {
    "meningioma": "a growth arising from the membranes covering the brain (often slow-growing)",
    "glioma": "a growth arising from the brain's supporting cells",
    "pituitary adenoma": "a growth in the pituitary gland at the base of the brain",
    "haemorrhage": "bleeding", "hemorrhage": "bleeding", "infarct": "an area of brain tissue that has lost its blood supply",
    "hydrocephalus": "extra fluid build-up inside the brain's fluid spaces", "midline shift": "the brain being pushed slightly off-centre",
    "mass": "an abnormal growth or lump", "lesion": "an abnormal area", "oedema": "swelling", "edema": "swelling", "tumour": "a growth", "tumor": "a growth",
}


def build_summary(draft: dict) -> str | None:
    pos, neg = [], []
    for s in draft["sections"]:
        if s["key"] not in ("findings", "impression"):
            continue
        for g in s["segments"]:
            if g["status"] != "accepted":
                continue
            for m in extract_mentions(g["text"]):
                g_ = GLOSS.get(m.finding)
                if not g_:
                    continue
                side = f" on the {m.laterality} side" if m.laterality else ""
                (neg if m.negated else pos).append(f"{m.finding}{side}: {g_}")
    if not pos and not neg:
        return None
    lines = ["Your brain scan has been looked at by a radiologist (a doctor who specialises in scans).", ""]
    if pos:
        lines.append("What the report mentions:")
        lines += [f"- {p}" for p in dict.fromkeys(pos)]
    if neg:
        lines.append("Things the report says were NOT seen:")
        lines += [f"- {n.split(':')[0]}" for n in dict.fromkeys(neg)]
    lines += ["", "This is a simplified explanation only. It does not replace the signed report or a conversation with your doctor, "
                  "who will explain what the findings mean for you and what happens next."]
    return "\n".join(lines)
