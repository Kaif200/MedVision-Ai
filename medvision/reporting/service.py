"""Reporting workflow service: used by the API router and the Streamlit page (in-process)."""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from . import analysis as A
from . import checks as C
from . import draft as D
from . import history as H
from . import patient_summary as PS
from . import store as S
from . import voice as V
from .dicom_io import load_study, select_slices, to_uint8
from .templates import get_template


class CaseError(ValueError):
    pass


def _study(cid: str):
    p = S.case_dir(cid) / "dicom"
    if not p.exists():
        raise CaseError("Case not found.")
    return load_study(p)


def _case(cid: str):
    c = S.get_case(cid)
    if c is None:
        raise CaseError("Case not found.")
    return c


def create_case(dicom_files: list[tuple[str, bytes]], history_files: list[tuple[str, bytes | str]] | None = None, template: str | None = None,
                models: tuple[str, ...] | None = None) -> dict:
    t0 = time.perf_counter()
    study = load_study(dicom_files)
    main = study.main_series()
    ana = A.analyze(study, models=models)
    items = H.extract_items(history_files or [], patient_id=study.patient_id)
    hs = H.relevant_summary(items)
    tpl = get_template(template, main.modality)
    draft = D.build_draft(study, ana, hs, tpl)
    draft["timing"]["total_s"] = round(time.perf_counter() - t0, 3)
    keep = [(n, b) for n, b in dicom_files if isinstance(b, (bytes, bytearray))]
    cid = S.create_case(study.patient_id, main.modality, dict(
        header=draft["header"], analysis={k: v for k, v in ana.items()}, history=[i.as_dict() for i in items], history_summary=hs,
        template=tpl["name"], timing=draft["timing"], signoff=None), keep if keep else _flatten(dicom_files))
    S.save_draft(cid, draft, note="initial draft")
    S.audit(cid, "draft_generated", detail=dict(timing=draft["timing"], template=tpl["name"], n_history=len(items)))
    return get_state(cid)


def _flatten(src):
    return []


def get_state(cid: str) -> dict:
    c = _case(cid)
    v, draft = S.latest_draft(cid)
    meta = c.meta or {}
    chk = C.run_checks(draft, meta.get("history_summary"))
    return dict(id=cid, status=c.status, version=v, header=meta.get("header"), draft=draft, text=D.render_text(draft), checks=chk,
                analysis=_slim(meta.get("analysis", {})), timing=meta.get("timing"), signoff=meta.get("signoff"),
                history=[{k: i[k] for k in ("source", "date", "doc_type", "linked", "link_note", "critical")} for i in meta.get("history", [])])


def _slim(a: dict) -> dict:
    return {k: v for k, v in a.items() if k not in ("slices_preview_index",)}


def add_history(cid: str, history_files: list[tuple[str, bytes | str]]) -> dict:
    c = _case(cid)
    if c.status == "signed":
        raise CaseError("Report is signed; no further changes.")
    meta = c.meta
    study = _study(cid)
    old = [H.HistoryItem(**i) for i in meta.get("history", [])]
    items = H.extract_items(history_files, patient_id=study.patient_id)
    allitems = sorted(old + items, key=lambda x: x.date or "0000", reverse=True)
    hs = H.relevant_summary(allitems)
    v, cur = S.latest_draft(cid)
    new = D.build_draft(study, meta["analysis"], hs, get_template(meta["template"], c.modality))
    nd = D.clone(cur)
    for key in ("clinical_history", "comparison"):  # refresh only the history-derived sections; radiologist edits elsewhere are kept
        for i, s in enumerate(nd["sections"]):
            if s["key"] == key:
                nd["sections"][i] = D.section(new, key)
    nd["excluded_history"] = new["excluded_history"]
    S.update_meta(cid, history=[i.as_dict() for i in allitems], history_summary=hs)
    S.save_draft(cid, nd, note=f"history added ({len(items)} documents)")
    S.audit(cid, "history_added", detail=dict(files=[n for n, _ in history_files]))
    return get_state(cid)


def apply_edit(cid: str, text: str, active: str | None = None, confirm: bool = False, actor: str = "radiologist",
               asr_low_conf: list[str] | None = None, source: str = "typed") -> dict:
    c = _case(cid)
    if c.status == "signed":
        raise CaseError("Report is signed; no further changes.")
    v, draft = S.latest_draft(cid)
    res = V.handle_utterance(draft, text, active=active, confirm=confirm, asr_low_conf=asr_low_conf, history=S.previous_drafts(cid))
    out = dict(status=res["status"], message=res["message"], reasons=res.get("reasons", []), changes=res.get("changes", []),
               normalized_text=res.get("normalized_text"), op=res.get("op"), active_section=res.get("active_section"))
    if res["status"] == "applied" and res.get("draft") is not None and res["op"] not in ("goto",):
        S.save_draft(cid, res["draft"], author=actor, note=f"{source}: {text[:120]}")
        S.audit(cid, "edit_applied", actor=actor, detail=dict(source=source, raw=text, normalized=res.get("normalized_text"), op=res["op"],
                                                                changes=res["changes"], confirmed=confirm))
    elif res["status"] == "needs_confirmation":
        S.audit(cid, "edit_pending_confirmation", actor=actor, detail=dict(raw=text, reasons=res.get("reasons")))
    out["state"] = get_state(cid)
    return out


def transcribe_and_edit(cid: str, audio: bytes, active: str | None = None, language: str = "en", confirm: bool = False, actor: str = "radiologist") -> dict:
    r = V.transcribe(audio, language)
    low = V.low_confidence_words(r["words"])
    out = apply_edit(cid, r["text"], active=active, confirm=confirm, actor=actor, asr_low_conf=low or None, source="voice")
    out["transcript"] = r["text"]
    out["low_confidence_words"] = low
    return out


def slice_png(cid: str, index: int | None = None, size: int = 384) -> bytes:
    study = _study(cid)
    s = study.main_series()
    idx = select_slices(s, 9)
    i = idx[len(idx) // 2] if index is None else max(0, min(s.n - 1, index))
    im = Image.fromarray(to_uint8(s.instances[i])).convert("L").resize((size, size))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def n_slices(cid: str) -> int:
    return _study(cid).main_series().n


def sign_off(cid: str, radiologist: str, images_reviewed: bool) -> dict:
    c = _case(cid)
    if c.status == "signed":
        raise CaseError("Already signed.")
    v, draft = S.latest_draft(cid)
    blockers = C.signoff_blockers(draft, radiologist, images_reviewed, c.meta.get("history_summary"))
    if blockers:
        S.audit(cid, "signoff_refused", actor=radiologist or "unknown", detail=dict(blockers=blockers))
        return dict(signed=False, blockers=blockers)
    from datetime import datetime
    so = dict(radiologist=radiologist.strip(), at=datetime.now().isoformat(timespec="seconds"), version=v)
    S.update_meta(cid, signoff=so, status="signed")
    S.audit(cid, "signed_off", actor=radiologist, detail=so)
    return dict(signed=True, signoff=so, state=get_state(cid))


def final_text(cid: str) -> str:
    v, draft = S.latest_draft(cid)
    c = _case(cid)
    t = D.render_text(draft, tags=c.status != "signed")
    if c.status == "signed":
        so = c.meta["signoff"]
        t += f"\n\nElectronically signed by {so['radiologist']} on {so['at']} (draft version {so['version']})."
    else:
        t += "\n\nDRAFT - NOT SIGNED. Not a final report."
    return t


def patient_summary(cid: str) -> dict:
    c = _case(cid)
    if c.status != "signed":
        raise CaseError("A plain-language summary can only be generated from a signed report.")
    v, draft = S.latest_draft(cid)
    t = PS.build_summary(draft)
    S.audit(cid, "patient_summary_generated", detail=dict(has_content=bool(t)))
    return dict(summary=t, note="Template-based simplification of the signed report. Not a replacement for the report.")
