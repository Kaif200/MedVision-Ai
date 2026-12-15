"""Report draft model: sections made of provenance-tagged segments.

Segment sources:  ai_image (AI observation of the CURRENT scan) | history (extracted from the patient's records, with file + date)
                  | template (open prompt / technique) | radiologist (typed or dictated)
Segment status:   pending_review (needs a radiologist decision) | accepted | rejected
Observations from the current scan and information from the history are kept in separate sections, and the rendered text
labels AI-suggested content as unverified until the radiologist accepts or edits it.
"""
from __future__ import annotations

import copy
import itertools
import time
from datetime import datetime

from .dicom_io import Study, pixel_spacing, slice_thickness
from .templates import PLACEHOLDER

_ids = itertools.count(1)


def seg(text: str, source: str, ref: str = "", status: str = "accepted") -> dict:
    return dict(id=f"s{next(_ids)}_{int(time.time() * 1000) % 100000}", text=text, source=source, ref=ref, status=status)


def _fmt_date(d: str | None) -> str:
    if not d:
        return "date unknown"
    try:
        return datetime.fromisoformat(d).strftime("%d %b %Y")
    except ValueError:
        return d


def _mention_text(m: dict) -> str:
    parts = [m.get("laterality"), m.get("anatomy"), m.get("finding")]
    t = " ".join(p for p in parts if p)
    if m.get("measurements_mm"):
        ms = m["measurements_mm"][:3]
        t += " (" + " x ".join(f"{v:g}" for v in ms) + " mm)"
    return t


def build_draft(study: Study, analysis: dict, hist: dict | None, template: dict, series_description: str | None = None) -> dict:
    t0 = time.perf_counter()
    main = study.main_series()
    thick = slice_thickness(main)
    tech = template.get("technique", "").format(series=series_description or main.description or "series as provided", n=main.n,
                                                  thickness=f"{thick:g} mm" if thick else "not stated")
    sections = []
    for sec in template["sections"]:
        s = dict(key=sec["key"], title=sec["title"], kind=sec["kind"], segments=[])
        k = sec["key"]
        if k == "technique":
            s["segments"].append(seg(tech, "template", status="accepted"))
        elif k == "clinical_history":
            s["segments"] += _history_segments(hist)
        elif k == "comparison":
            s["segments"] += _comparison_segments(hist)
        elif k == "findings":
            s["segments"] += _findings_segments(analysis, template)
        elif k == "impression":
            s["segments"] += _impression_segments(analysis)
        sections.append(s)
    alerts = []
    if analysis.get("critical_potential"):
        alerts.append(dict(level="potentially_critical", text="AI suggests a possible mass lesion with high agreement. UNVERIFIED: review the images now and "
                                                              "communicate to the referrer per department policy if confirmed.", source="ai_image"))
    if hist:
        for pr in hist.get("prior_studies", []):
            for f in pr["findings"]:
                from .nlp import is_critical
                if is_critical(f["finding"]):
                    alerts.append(dict(level="history_critical", text=f"Prior report ({_fmt_date(pr['date'])}, {pr['source']}) mentions {_mention_text(f)}.",
                                       source="history"))
    alerts += [dict(level="warning", text=w, source="ai_image") for w in analysis.get("warnings", [])]
    return dict(
        template=template["name"], created=datetime.now().isoformat(timespec="seconds"),
        header=dict(patient=study.patient_name_masked, patient_id=study.patient_id, age=study.patient_age, sex=study.patient_sex,
                    study_date=study.study_date, study=study.description, modality=study.modality,
                    pixel_spacing=pixel_spacing(main), study_uid=study.study_uid),
        sections=sections, alerts=alerts,
        timing=dict(analysis_s=analysis.get("timing", {}).get("total_s"), assembly_s=round(time.perf_counter() - t0, 4)),
        excluded_history=hist.get("excluded", []) if hist else [], ai_supported=analysis.get("supported", False),
    )


def _history_segments(hist: dict | None) -> list[dict]:
    if not hist or not hist.get("n_linked"):
        return [seg(PLACEHOLDER + " (no linked history provided)", "template", status="pending_review")]
    out = []
    r = hist.get("reason_for_study")
    if r:
        out.append(seg(r["text"], "history", f"{r['source']}, {_fmt_date(r['date'])}"))
    for cat, rows in hist.get("context", {}).items():
        by_term: dict[str, list] = {}
        for x in rows:
            by_term.setdefault(x["term"], []).append(f"{x['source']}, {_fmt_date(x['date'])}")
        txt = f"{cat.capitalize()}: " + "; ".join(f"{t} ({'; '.join(sorted(set(src)))})" for t, src in by_term.items()) + "."
        out.append(seg(txt, "history", "multiple sources"))
    return out or [seg(PLACEHOLDER + " (history provided but no clinical context recognised)", "template", status="pending_review")]


def _comparison_segments(hist: dict | None) -> list[dict]:
    if not hist or not hist.get("prior_studies"):
        return [seg("No prior imaging report provided.", "template", status="accepted")]
    out = []
    for pr in hist["prior_studies"]:
        pos = "; ".join(_mention_text(m) for m in pr["findings"]) or "no abnormal finding recorded"
        neg = "; ".join(f"no {m['finding']}" for m in pr["negatives"][:5])
        out.append(seg(f"Prior study report ({_fmt_date(pr['date'])}): {pos}." + (f" Documented negatives: {neg}." if neg else ""), "history",
                       f"{pr['source']}, {_fmt_date(pr['date'])}"))
    out.append(seg("Interval change: " + PLACEHOLDER, "template", status="pending_review"))
    return out


def _findings_segments(analysis: dict, template: dict) -> list[dict]:
    out = []
    for o in analysis.get("observations", []):
        out.append(seg(o["text"], "ai_image", f"AI ({', '.join(analysis.get('models_used', []))})", status="pending_review"))
    if not analysis.get("supported"):
        out.append(seg("No automated image analysis is available for this study; findings below must be entered by the radiologist.",
                       "template", status="accepted"))
    for p in template.get("prompts", {}).get("findings_open", []):
        out.append(seg(f"{p}: {PLACEHOLDER}", "template", status="pending_review"))
    return out


def _impression_segments(analysis: dict) -> list[dict]:
    if analysis.get("suggestions"):
        s = analysis["suggestions"][0]
        return [seg(f"Possible {s['label'].lower()}-type lesion (AI suggestion, {s['confidence']} confidence) - radiologist to confirm, characterise "
                    "and correlate clinically.", "ai_image", "AI impression", status="pending_review")]
    return [seg("Impression: " + PLACEHOLDER, "template", status="pending_review")]


# ------------------------------------------------------------------------------------------ access / render
def section(draft: dict, key: str) -> dict:
    for s in draft["sections"]:
        if s["key"] == key:
            return s
    raise KeyError(f"No section '{key}'. Sections: {[s['key'] for s in draft['sections']]}")


def find_section_by_name(draft: dict, name: str) -> dict | None:
    n = name.lower().strip().rstrip("s")
    for s in draft["sections"]:
        if n in (s["key"].lower().rstrip("s"), s["title"].lower().rstrip("s"), s["key"].replace("_", " ").lower().rstrip("s")):
            return s
    for s in draft["sections"]:
        if n and (n in s["title"].lower() or n in s["key"].replace("_", " ").lower()):
            return s
    return None


def render_text(draft: dict, tags: bool = True) -> str:
    h = draft["header"]
    lines = [f"PATIENT: {h['patient']}   ID: {h['patient_id']}   AGE/SEX: {h['age']}/{h['sex']}   STUDY: {h['study']} ({h['modality']}), {h['study_date']}", ""]
    for s in draft["sections"]:
        lines.append(s["title"].upper())
        for g in s["segments"]:
            if g["status"] == "rejected":
                continue
            t = g["text"]
            if tags:
                if g["source"] == "ai_image" and g["status"] == "pending_review":
                    t += "  [AI-suggested, unverified]"
                elif g["source"] == "history":
                    t += f"  [history: {g['ref']}]" if g["ref"] else "  [history]"
            lines.append("- " + t)
        lines.append("")
    return "\n".join(lines).strip()


def open_placeholders(draft: dict) -> list[dict]:
    out = []
    for s in draft["sections"]:
        for g in s["segments"]:
            if g["status"] != "rejected" and PLACEHOLDER in g["text"]:
                out.append(dict(section=s["title"], segment=g["id"], text=g["text"]))
    return out


def pending_reviews(draft: dict) -> list[dict]:
    return [dict(section=s["title"], segment=g["id"], text=g["text"]) for s in draft["sections"] for g in s["segments"]
            if g["status"] == "pending_review" and PLACEHOLDER not in g["text"]]


def clone(draft: dict) -> dict:
    return copy.deepcopy(draft)
