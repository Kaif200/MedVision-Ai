"""FastAPI backend: inference, explainability, comparison, history, reports, monitoring and training."""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from .. import db
from ..config import (DISCLAIMER, MODEL_LABELS, MODEL_NAMES, RUNS_DIR, TASKS, UPLOAD_DIR, ensure_dirs, run_dir,
                      task_cfg)
from ..data import folder_available
from ..inference import Registry, available_models
from ..preprocess import ImageValidationError, validate_upload
from ..xai.explain import explain_all

from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def lifespan(_app):
    ensure_dirs()
    db.get_session_factory()
    yield


app = FastAPI(title="MedVision AI API", version="1.0.0", lifespan=lifespan,
              description="Clinical decision-support RESEARCH prototype. " + DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
from .reporting_routes import router as reporting_router  # noqa: E402

app.include_router(reporting_router)
registry = Registry()
METHODS = ("gradcam", "gradcampp", "shap", "lime")


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _check(task: str, model: str):
    if task not in TASKS:
        raise HTTPException(404, f"Unknown task '{task}'")
    if model not in MODEL_NAMES:
        raise HTTPException(404, f"Unknown model '{model}'")
    if model not in available_models(task):
        raise HTTPException(409, f"Model '{model}' is not trained for task '{task}'. Train it first (POST /train).")


def _default_model(task: str) -> str:
    if task not in TASKS:
        raise HTTPException(404, f"Unknown task '{task}'")
    ms = available_models(task)
    if not ms:
        raise HTTPException(409, f"No trained models for task '{task}'. Train one first (POST /train).")
    best, auc = ms[0], -1
    for m in ms:
        f = run_dir(task, m) / "metrics.json"
        if f.exists():
            a = json.loads(f.read_text())["test"]["roc_auc"]
            if a > auc:
                best, auc = m, a
    return best


async def _read_image(file: UploadFile, task: str):
    data = await file.read()
    try:
        img, warns = validate_upload(data, file.filename or "upload", task)
    except ImageValidationError as e:
        raise HTTPException(422, str(e))
    return img, warns


# ------------------------------------------------------------------ meta
@app.get("/health")
def health():
    return {"status": "ok", "tasks_ready": [t for t in TASKS if available_models(t)], "time": time.time()}


@app.get("/disclaimer")
def disclaimer():
    return {"disclaimer": DISCLAIMER}


@app.get("/tasks")
def tasks():
    out = {}
    for t, c in TASKS.items():
        d = {"title": c["title"], "classes": c["classes"], "origin": c["origin"], "source": c["source"],
             "models": available_models(t)}
        if c["source"] == "folder":
            d["dataset_available"] = folder_available(t)
        else:
            d["dataset_available"] = True  # MedMNIST downloads automatically on first use
        out[t] = d
    return {"tasks": out, "model_labels": MODEL_LABELS}


# ------------------------------------------------------------------ inference
@app.post("/predict")
async def predict(file: UploadFile = File(...), task: str = Form(...), model: str | None = Form(None),
                  explain: bool = Form(True), mc_samples: int = Form(20), tta: bool = Form(True)):
    model = model or _default_model(task)
    _check(task, model)
    img, vwarns = await _read_image(file, task)
    pred = registry.get(task, model)
    r = pred.predict(img, mc_samples=max(0, min(mc_samples, 100)), tta=tta)
    pre = r.pop("preprocessed")
    r["warnings"] = vwarns + r["warnings"]

    orig = np.asarray(img.resize((256, 256), Image.LANCZOS))
    overlay = cam = None
    if explain:
        e = explain_all(pred, pre, r["pred_index"], ("gradcampp",))
        overlay, cam = e["gradcampp"]["overlay"], e["gradcampp"]["heatmap"]

    rec = db.add_analysis(filename=(file.filename or "upload")[:255], task=task, model=model,
                          model_version=r["model_version"], pred_class=r["pred_class"], confidence=r["confidence"],
                          entropy=r["entropy"], is_ood=int(r["is_ood"]), low_confidence=int(r["low_confidence"]),
                          probabilities=r["probabilities"], warnings=r["warnings"])
    d = UPLOAD_DIR / str(rec.id)
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(orig).save(d / "original.png")  # re-encoded: EXIF/metadata stripped
    Image.fromarray(pre).save(d / "preprocessed.png")
    if overlay is not None:
        Image.fromarray(overlay).save(d / "overlay.png")
    with db.get_session_factory()() as s:
        a = s.get(db.Analysis, rec.id)
        a.image_path, a.heatmap_path = str(d / "original.png"), str(d / "overlay.png") if overlay is not None else ""
        s.commit()

    return {"analysis_id": rec.id, **r, "disclaimer": DISCLAIMER,
            "original_png": _png_b64(orig), "preprocessed_png": _png_b64(
                np.asarray(Image.fromarray(pre).resize((256, 256), Image.NEAREST))),
            "overlay_png": _png_b64(overlay) if overlay is not None else None,
            "explanation_note": "Highlighted regions are model explanations, not confirmed disease locations."}


@app.get("/explain/{analysis_id}")
def explain(analysis_id: int, methods: str = "gradcam,gradcampp", lime_samples: int = 400, shap_samples: int = 40):
    a = db.get_analysis(analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    ms = [m for m in methods.split(",") if m]
    bad = [m for m in ms if m not in METHODS]
    if bad:
        raise HTTPException(422, f"Unknown methods {bad}; choose from {METHODS}")
    _check(a.task, a.model)
    pred = registry.get(a.task, a.model)
    pre = np.asarray(Image.open(UPLOAD_DIR / str(a.id) / "preprocessed.png").convert("RGB"))
    ci = pred.classes.index(a.pred_class)
    try:
        e = explain_all(pred, pre, ci, ms, lime_samples=max(50, min(lime_samples, 2000)), shap_samples=max(5, min(shap_samples, 200)))
    except Exception as ex:  # keep the API usable if one XAI backend fails
        raise HTTPException(500, f"Explanation failed: {ex}")
    orig = np.asarray(Image.open(UPLOAD_DIR / str(a.id) / "original.png").convert("RGB"))
    return {"analysis_id": a.id, "explained_class": a.pred_class, "original_png": _png_b64(orig),
            "methods": {m: {"overlay_png": _png_b64(e[m]["overlay"]),
                            "heatmap_png": _png_b64(np.asarray(Image.fromarray((e[m]["heatmap"] * 255).astype(np.uint8)).resize((256, 256)).convert("RGB")))}
                        for m in ms},
            "note": "Model explanations only - not confirmed disease locations."}


@app.post("/compare")
async def compare(file: UploadFile = File(...), task: str = Form(...)):
    models = available_models(task)
    if not models:
        raise HTTPException(409, f"No trained models for task '{task}'.")
    img, vwarns = await _read_image(file, task)
    out = []
    for m in models:
        r = registry.get(task, m).predict(img, mc_samples=10)
        r.pop("preprocessed")
        out.append({k: r[k] for k in ("model", "model_version", "pred_class", "confidence", "probabilities",
                                       "is_ood", "low_confidence", "entropy")})
    classes = list(out[0]["probabilities"])
    mean = np.mean([[o["probabilities"][c] for c in classes] for o in out], 0)
    votes = [o["pred_class"] for o in out]
    return {"task": task, "warnings": vwarns, "results": out,
            "ensemble": {"pred_class": classes[int(mean.argmax())], "confidence": float(mean.max()),
                         "probabilities": dict(zip(classes, mean.tolist())),
                         "agreement": float(np.mean([v == classes[int(mean.argmax())] for v in votes]))},
            "disagreement": len(set(votes)) > 1}


# ------------------------------------------------------------------ history / reports
@app.get("/history")
def history(limit: int = 50, task: str | None = None):
    return {"items": [db.to_dict(a) for a in db.list_analyses(min(limit, 500), task)]}


@app.get("/history/{analysis_id}")
def history_item(analysis_id: int):
    a = db.get_analysis(analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    d = db.to_dict(a)
    for k, f in (("original_png", "original.png"), ("overlay_png", "overlay.png")):
        p = UPLOAD_DIR / str(a.id) / f
        d[k] = base64.b64encode(p.read_bytes()).decode() if p.exists() else None
    return d


class Feedback(BaseModel):
    true_label: str | None = Field(None, description="Clinician-confirmed class (used for live monitoring)")
    notes: str | None = None


@app.post("/history/{analysis_id}/feedback")
def feedback(analysis_id: int, fb: Feedback):
    a0 = db.get_analysis(analysis_id)
    if a0 is None:
        raise HTTPException(404, "Analysis not found")
    if fb.true_label and fb.true_label not in task_cfg(a0.task)["classes"]:
        raise HTTPException(422, f"true_label must be one of {task_cfg(a0.task)['classes']}")
    return db.to_dict(db.update_feedback(analysis_id, fb.true_label, fb.notes))


@app.delete("/history/{analysis_id}")
def delete_item(analysis_id: int):
    import shutil
    if not db.delete_analysis(analysis_id):
        raise HTTPException(404, "Analysis not found")
    shutil.rmtree(UPLOAD_DIR / str(analysis_id), ignore_errors=True)
    return {"deleted": analysis_id}


@app.get("/report/{analysis_id}.pdf")
def report(analysis_id: int):
    from ..reports import build_pdf
    a = db.get_analysis(analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    d = UPLOAD_DIR / str(a.id)
    if not (d / "original.png").exists():
        raise HTTPException(410, "Stored images for this analysis are gone.")
    extra = {}
    overlay = (d / "overlay.png").read_bytes() if (d / "overlay.png").exists() else None
    metrics = None
    f = run_dir(a.task, a.model) / "metrics.json"
    if f.exists():
        metrics = json.loads(f.read_text())
    if _check_ok(a.task, a.model) and (d / "preprocessed.png").exists():
        try:  # add Grad-CAM (non-plus) as a second view for the report
            pred = registry.get(a.task, a.model)
            pre = np.asarray(Image.open(d / "preprocessed.png").convert("RGB"))
            e = explain_all(pred, pre, pred.classes.index(a.pred_class), ("gradcam",))
            extra["Grad-CAM overlay"] = _png_bytes(e["gradcam"]["overlay"])
        except Exception:
            pass
    pdf = build_pdf(db.to_dict(a), (d / "original.png").read_bytes(), overlay, metrics, extra)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="medvision_report_{a.id}.pdf"'})


def _check_ok(task, model) -> bool:
    return model in available_models(task)


# ------------------------------------------------------------------ analytics / monitoring
@app.get("/stats")
def stats():
    s = db.stats()
    s["models_trained"] = {t: available_models(t) for t in TASKS}
    best = {}
    for t in TASKS:
        for m in available_models(t):
            f = run_dir(t, m) / "metrics.json"
            if f.exists():
                te = json.loads(f.read_text())["test"]
                if t not in best or te["accuracy"] > best[t]["accuracy"]:
                    best[t] = {"model": m, "accuracy": te["accuracy"], "roc_auc": te["roc_auc"], "n_test": te["n"]}
    s["best_test_performance"] = best
    return s


@app.get("/metrics/{task}")
def metrics(task: str):
    if task not in TASKS:
        raise HTTPException(404, "Unknown task")
    models = {}
    for m in available_models(task) + ["ensemble"]:
        d = run_dir(task, m)
        if (d / "metrics.json").exists():
            met = json.loads((d / "metrics.json").read_text())
            hist = json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else None
            models[m] = {"metrics": met, "history": hist}
    research = RUNS_DIR / "research" / f"{task}.json"
    return {"task": task, "classes": task_cfg(task)["classes"], "models": models,
            "research": json.loads(research.read_text()) if research.exists() else None}


# ------------------------------------------------------------------ training jobs
class TrainRequest(BaseModel):
    task: str
    models: list[str] = ["custom_cnn", "resnet50"]
    epochs: int = Field(5, ge=1, le=60)
    size: int = Field(64, ge=28, le=224)
    max_train: int | None = Field(None, ge=50)
    pretrained: bool = True


JOB: dict = {"state": "idle", "log": [], "request": None, "started": None, "finished": None, "error": None}
_job_lock = threading.Lock()


def _run_job(req: TrainRequest):
    from ..train import train_model
    try:
        for m in req.models:
            JOB["current"] = m
            train_model(req.task, m, req.epochs, 64, None, req.size, pretrained=req.pretrained,
                        max_train=req.max_train, progress_cb=lambda r: JOB["log"].append(r))
        registry.invalidate(req.task)
        JOB["state"] = "done"
    except Exception as e:
        JOB["state"], JOB["error"] = "failed", repr(e)
    finally:
        JOB["finished"] = time.time()


@app.post("/train", status_code=202)
def train(req: TrainRequest, bg: BackgroundTasks):
    if req.task not in TASKS:
        raise HTTPException(404, "Unknown task")
    bad = [m for m in req.models if m not in MODEL_NAMES or m in ("biomedclip", "mobilenet_v2_adv")]
    if bad:
        raise HTTPException(422, f"Unknown models {bad}")
    with _job_lock:
        if JOB["state"] == "running":
            raise HTTPException(409, "A training job is already running.")
        JOB.update(state="running", log=[], request=req.model_dump(), started=time.time(), finished=None, error=None)
    threading.Thread(target=_run_job, args=(req,), daemon=True).start()
    return {"status": "started", "request": req.model_dump()}


@app.get("/train/status")
def train_status():
    return {k: JOB.get(k) for k in ("state", "request", "started", "finished", "error", "current")} | {"log": JOB["log"][-50:]}
