"""Persistence for reporting cases: case record, versioned drafts, audit log. DICOM files are kept on local disk (on-premise)."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from .. import db
from ..config import DATA_DIR

CASE_DIR = DATA_DIR / "reporting"


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class RCase(db.Base):
    __tablename__ = "r_cases"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    patient_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    modality: Mapped[str] = mapped_column(String(8), default="")
    status: Mapped[str] = mapped_column(String(16), default="draft")     # draft | signed
    meta: Mapped[dict] = mapped_column(JSON, default=dict)               # study header, analysis, history summary, signoff


class RDraft(db.Base):
    __tablename__ = "r_drafts"
    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(String(32), index=True)
    version: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    author: Mapped[str] = mapped_column(String(64), default="system")
    note: Mapped[str] = mapped_column(String(255), default="")
    draft: Mapped[dict] = mapped_column(JSON)


class RAudit(db.Base):
    __tablename__ = "r_audit"
    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=_now)
    actor: Mapped[str] = mapped_column(String(64), default="system")
    action: Mapped[str] = mapped_column(String(64))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)


def _S():
    return db.get_session_factory()()


def case_dir(cid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", cid):
        raise KeyError("bad case id")
    return CASE_DIR / cid


def create_case(patient_id: str, modality: str, meta: dict, dicom_files: list[tuple[str, bytes]]) -> str:
    cid = uuid.uuid4().hex[:12]
    d = case_dir(cid) / "dicom"
    d.mkdir(parents=True, exist_ok=True)
    for i, (n, b) in enumerate(dicom_files):
        (d / f"{i:05d}.dcm").write_bytes(b)
    with _S() as s:
        s.add(RCase(id=cid, patient_id=patient_id or "", modality=modality, meta=meta))
        s.commit()
    audit(cid, "case_created", detail=dict(n_files=len(dicom_files), patient_id=patient_id))
    return cid


def get_case(cid: str) -> RCase | None:
    with _S() as s:
        return s.get(RCase, cid)


def update_meta(cid: str, **kw):
    with _S() as s:
        c = s.get(RCase, cid)
        if c is None:
            raise KeyError(cid)
        m = dict(c.meta or {})
        m.update(kw)
        c.meta = m
        if "status" in kw:
            c.status = kw["status"]
        s.commit()


def list_cases(limit: int = 50) -> list[dict]:
    with _S() as s:
        rows = s.scalars(select(RCase).order_by(RCase.created_at.desc()).limit(limit)).all()
        return [dict(id=r.id, created_at=r.created_at.isoformat(timespec="seconds"), patient_id=r.patient_id, modality=r.modality, status=r.status) for r in rows]


def save_draft(cid: str, draft: dict, author: str = "system", note: str = "") -> int:
    with _S() as s:
        last = s.scalars(select(RDraft.version).where(RDraft.case_id == cid).order_by(RDraft.version.desc()).limit(1)).first()
        v = (last or 0) + 1
        s.add(RDraft(case_id=cid, version=v, author=author, note=note[:255], draft=draft))
        s.commit()
    return v


def latest_draft(cid: str) -> tuple[int, dict] | None:
    with _S() as s:
        r = s.scalars(select(RDraft).where(RDraft.case_id == cid).order_by(RDraft.version.desc()).limit(1)).first()
        return (r.version, r.draft) if r else None


def draft_versions(cid: str) -> list[dict]:
    with _S() as s:
        rows = s.scalars(select(RDraft).where(RDraft.case_id == cid).order_by(RDraft.version)).all()
        return [dict(version=r.version, created_at=r.created_at.isoformat(timespec="seconds"), author=r.author, note=r.note) for r in rows]


def get_draft_version(cid: str, version: int) -> dict | None:
    with _S() as s:
        r = s.scalars(select(RDraft).where(RDraft.case_id == cid, RDraft.version == version)).first()
        return r.draft if r else None


def previous_drafts(cid: str, n: int = 1) -> list[dict]:
    with _S() as s:
        rows = s.scalars(select(RDraft).where(RDraft.case_id == cid).order_by(RDraft.version.desc()).offset(1).limit(n)).all()
        return [r.draft for r in rows]


def audit(cid: str, action: str, actor: str = "system", detail: dict | None = None):
    with _S() as s:
        s.add(RAudit(case_id=cid, actor=actor, action=action, detail=json.loads(json.dumps(detail or {}, default=str))))
        s.commit()


def get_audit(cid: str) -> list[dict]:
    with _S() as s:
        rows = s.scalars(select(RAudit).where(RAudit.case_id == cid).order_by(RAudit.pk)).all()
        return [dict(ts=r.ts.isoformat(timespec="seconds"), actor=r.actor, action=r.action, detail=r.detail) for r in rows]
