"""SQLite (default) / PostgreSQL persistence for analysis history and monitoring (SQLAlchemy 2)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .config import DATA_DIR, DB_URL


class Base(DeclarativeBase):
    pass


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    task: Mapped[str] = mapped_column(String(64), index=True)
    model: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(128))
    pred_class: Mapped[str] = mapped_column(String(64), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    entropy: Mapped[float] = mapped_column(Float, default=0.0)
    is_ood: Mapped[int] = mapped_column(Integer, default=0)
    low_confidence: Mapped[int] = mapped_column(Integer, default=0)
    probabilities: Mapped[dict] = mapped_column(JSON)
    warnings: Mapped[list] = mapped_column(JSON, default=list)
    image_path: Mapped[str] = mapped_column(String(512), default="")
    heatmap_path: Mapped[str] = mapped_column(String(512), default="")
    true_label: Mapped[str | None] = mapped_column(String(64), nullable=True)  # optional clinician feedback
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


def _register_models():
    from .reporting import store  # noqa: F401  (registers the reporting tables on Base)


_engine = None
_Session: sessionmaker | None = None


def get_session_factory() -> sessionmaker:
    global _engine, _Session
    if _Session is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        kw = {"connect_args": {"check_same_thread": False}} if DB_URL.startswith("sqlite") else {}
        _engine = create_engine(DB_URL, future=True, **kw)
        _register_models()
        Base.metadata.create_all(_engine)
        _Session = sessionmaker(_engine, expire_on_commit=False)
    return _Session


def reset_for_tests(url: str):
    global _engine, _Session
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    _engine = create_engine(url, future=True, **kw)
    _register_models()
    Base.metadata.create_all(_engine)
    _Session = sessionmaker(_engine, expire_on_commit=False)


def to_dict(a: Analysis) -> dict:
    return dict(id=a.id, created_at=a.created_at.isoformat(timespec="seconds"), filename=a.filename, task=a.task,
                model=a.model, model_version=a.model_version, pred_class=a.pred_class, confidence=a.confidence,
                entropy=a.entropy, is_ood=bool(a.is_ood), low_confidence=bool(a.low_confidence),
                probabilities=a.probabilities, warnings=a.warnings, true_label=a.true_label, notes=a.notes)


def add_analysis(**kw) -> Analysis:
    with get_session_factory()() as s:
        a = Analysis(**kw)
        s.add(a)
        s.commit()
        return a


def get_analysis(aid: int) -> Analysis | None:
    with get_session_factory()() as s:
        return s.get(Analysis, aid)


def list_analyses(limit: int = 50, task: str | None = None) -> list[Analysis]:
    with get_session_factory()() as s:
        q = select(Analysis).order_by(Analysis.created_at.desc(), Analysis.id.desc()).limit(limit)
        if task:
            q = q.where(Analysis.task == task)
        return list(s.scalars(q))


def update_feedback(aid: int, true_label: str | None, notes: str | None) -> Analysis | None:
    with get_session_factory()() as s:
        a = s.get(Analysis, aid)
        if a is None:
            return None
        a.true_label, a.notes = true_label, notes
        s.commit()
        return a


def delete_analysis(aid: int) -> bool:
    with get_session_factory()() as s:
        a = s.get(Analysis, aid)
        if a is None:
            return False
        s.delete(a)
        s.commit()
        return True


def stats() -> dict:
    """Aggregates for the dashboard and for live performance monitoring."""
    with get_session_factory()() as s:
        total = s.scalar(select(func.count(Analysis.id))) or 0
        dist = s.execute(select(Analysis.task, Analysis.pred_class, func.count()).group_by(Analysis.task, Analysis.pred_class)).all()
        rows = list(s.scalars(select(Analysis).order_by(Analysis.created_at)))
    labelled = [r for r in rows if r.true_label]
    return dict(
        total=total,
        distribution=[dict(task=t, pred_class=c, count=n) for t, c, n in dist],
        mean_confidence=float(sum(r.confidence for r in rows) / len(rows)) if rows else None,
        low_confidence_rate=float(sum(r.low_confidence for r in rows) / len(rows)) if rows else None,
        ood_rate=float(sum(r.is_ood for r in rows) / len(rows)) if rows else None,
        feedback_n=len(labelled),
        live_accuracy=float(sum(r.pred_class == r.true_label for r in labelled) / len(labelled)) if labelled else None,
        timeline=[dict(t=r.created_at.isoformat(timespec="seconds"), task=r.task, model=r.model,
                       confidence=r.confidence, is_ood=bool(r.is_ood), correct=(None if not r.true_label else r.pred_class == r.true_label))
                  for r in rows[-500:]],
    )
