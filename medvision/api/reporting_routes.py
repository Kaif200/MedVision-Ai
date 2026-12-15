"""/reporting/* endpoints (AI-assisted brain CT/MRI reporting workflow)."""
from __future__ import annotations

import io
import json
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from ..reporting import service as SV
from ..reporting import store as ST
from ..reporting import voice as V
from ..reporting.dicom_io import DicomError
from ..reporting.templates import list_templates

router = APIRouter(prefix="/reporting", tags=["reporting"])
MAX_BYTES = 800 * 1024 * 1024


async def _read(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    out, total = [], 0
    for f in files:
        b = await f.read()
        total += len(b)
        if total > MAX_BYTES:
            raise HTTPException(413, "Upload too large.")
        out.append((f.filename or "file", b))
    return out


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except DicomError as e:
        raise HTTPException(422, str(e))
    except (SV.CaseError, KeyError) as e:
        raise HTTPException(404 if "not found" in str(e).lower() or isinstance(e, KeyError) else 409, str(e))
    except V.ASRUnavailable as e:
        raise HTTPException(501, str(e))


@router.get("/templates")
def templates():
    return {k: v for k, v in list_templates().items()}


@router.get("/cases")
def cases():
    return ST.list_cases()


@router.post("/cases", status_code=201)
async def create(dicom: list[UploadFile] = File(...), history: list[UploadFile] = File(default=[]), template: str | None = Form(None)):
    d, h = await _read(dicom), await _read(history)
    return _guard(SV.create_case, d, h, template)


@router.get("/cases/{cid}")
def state(cid: str):
    return _guard(SV.get_state, cid)


@router.post("/cases/{cid}/history")
async def add_history(cid: str, history: list[UploadFile] = File(...)):
    return _guard(SV.add_history, cid, await _read(history))


@router.get("/cases/{cid}/slice.png")
def slice_png(cid: str, index: int | None = None):
    return Response(_guard(SV.slice_png, cid, index), media_type="image/png")


@router.post("/cases/{cid}/edit")
def edit(cid: str, text: str = Form(...), active_section: str | None = Form(None), confirm: bool = Form(False), actor: str = Form("radiologist")):
    return _guard(SV.apply_edit, cid, text, active_section, confirm, actor)


@router.post("/cases/{cid}/voice")
async def voice(cid: str, audio: UploadFile = File(...), active_section: str | None = Form(None), confirm: bool = Form(False),
                language: str = Form("en"), actor: str = Form("radiologist")):
    return _guard(SV.transcribe_and_edit, cid, await audio.read(), active_section, language, confirm, actor)


@router.post("/cases/{cid}/signoff")
def signoff(cid: str, radiologist: str = Form(""), images_reviewed: bool = Form(False)):
    r = _guard(SV.sign_off, cid, radiologist, images_reviewed)
    if not r["signed"]:
        raise HTTPException(409, json.dumps(r["blockers"]))
    return r


@router.get("/cases/{cid}/report.txt", response_class=PlainTextResponse)
def report_text(cid: str):
    return _guard(SV.final_text, cid)


@router.get("/cases/{cid}/patient-summary")
def patient_summary(cid: str):
    return _guard(SV.patient_summary, cid)


@router.get("/cases/{cid}/audit")
def audit(cid: str):
    _guard(SV.get_state, cid)
    return ST.get_audit(cid)


@router.get("/cases/{cid}/versions")
def versions(cid: str):
    return ST.draft_versions(cid)
