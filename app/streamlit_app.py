"""MedVision AI - Streamlit healthcare dashboard (talks to the FastAPI backend)."""
import base64
import io
import os
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medvision import plots  # noqa: E402

API = os.environ.get("MEDVISION_API", "http://127.0.0.1:8000")
LABELS = {"custom_cnn": "Custom CNN", "resnet50": "ResNet50", "efficientnet_b0": "EfficientNetB0",
          "densenet121": "DenseNet121", "mobilenet_v2": "MobileNetV2", "vit_tiny": "ViT-Tiny", "biomedclip": "BiomedCLIP probe", "mobilenet_v2_adv": "MobileNetV2 (adv. trained)", "ensemble": "Ensemble"}
DISCLAIMER = ("Research prototype - not a medical device and not for diagnosis. Highlighted regions are model "
              "explanations, NOT confirmed disease locations. A qualified clinician must review all outputs.")

st.set_page_config(page_title="MedVision AI", page_icon=None, layout="wide")
# Visual system follows the unslop design rules (CC BY 4.0, Damir Sokolovsky, github.com/heydamir/unslop):
# neutral tinted surfaces, one accent, hairline borders, 4px spacing grid, weights 400/500, tabular figures.
st.markdown("""
<style>
:root{--accent:#1d4ed8;--ink:#14171c;--ink2:#4b5563;--ink3:#6b7280;--line:rgba(20,23,28,.09);--surface:#f6f7f9;--warn:#8a3b12;--warnbg:#fbf3ec}
html,body,[class*="css"]{font-family:Inter,"Segoe UI",system-ui,sans-serif}
.block-container{padding:24px 32px 48px;max-width:1520px}
h1{font-size:1.5rem!important;font-weight:600!important;letter-spacing:0!important;margin-bottom:4px}
h2,h3{font-size:1.05rem!important;font-weight:500!important;letter-spacing:0!important}
[data-testid=stSidebar]{min-width:248px;max-width:248px;border-right:1px solid var(--line)}
[data-testid=stSidebar] h1{font-size:1.05rem!important;font-weight:600!important}
[data-testid=stMetric]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 20px}
[data-testid=stMetricValue]{font-variant-numeric:tabular-nums;font-weight:500;font-size:1.6rem}
[data-testid=stMetricLabel] p{color:var(--ink3);font-size:.8rem;text-transform:none;letter-spacing:0}
[data-testid=stDataFrame]{font-variant-numeric:tabular-nums}
.credit{margin-top:12px;font-size:.8rem;color:var(--ink2);text-align:center;letter-spacing:.01em}
.credit b{color:var(--ink);font-weight:600}
.note{border:1px solid var(--line);background:var(--surface);padding:12px 16px;border-radius:10px;font-size:.84rem;color:var(--ink2);line-height:1.5}
.warn{border:1px solid rgba(138,59,18,.25);background:var(--warnbg);padding:8px 12px;border-radius:8px;margin:4px 0;font-size:.88rem;color:var(--warn)}
.ok{border:1px solid var(--line);background:var(--surface);padding:8px 12px;border-radius:8px;margin:4px 0;font-size:.88rem;color:var(--ink2)}
.stButton>button,.stDownloadButton>button{border-radius:8px;font-weight:500;transition:color .15s,background-color .15s,border-color .15s}
button:focus-visible{outline:2px solid var(--accent)!important;outline-offset:2px}
[data-testid=stImage] img{border-radius:10px;border:1px solid var(--line)}
[data-testid=stSidebar] [role=radiogroup] label{padding:6px 10px;border-radius:8px;margin:1px 0;transition:background-color .15s}
[data-testid=stSidebar] [role=radiogroup] label:hover{background:var(--surface)}
.brand{padding:4px 0 14px}.brand b{font-size:1.1rem;font-weight:600;color:var(--ink)}.brand span{display:block;font-size:.78rem;color:var(--ink3);margin-top:2px}
.sub{color:var(--ink3);font-size:.92rem;margin:-4px 0 20px}
.chip{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.76rem;font-weight:500;border:1px solid var(--line);background:var(--surface);color:var(--ink2);margin-right:6px}
.chip.accent{background:rgba(29,78,216,.10);border-color:rgba(29,78,216,.28);color:var(--accent)}
.chip.warn{background:var(--warnbg);border-color:rgba(138,59,18,.28);color:var(--warn)}
.card{border:1px solid var(--line);border-radius:14px;padding:20px;background:var(--surface);height:100%}
.card .t{font-size:.8rem;color:var(--ink3);margin-bottom:6px}.card .v{font-size:1.9rem;font-weight:500;font-variant-numeric:tabular-nums;line-height:1.1}
.card .m{font-size:.82rem;color:var(--ink2);margin:6px 0 12px}
.bar{height:6px;border-radius:99px;background:var(--line);overflow:hidden}.bar>i{display:block;height:100%;background:var(--accent);border-radius:99px}
.hero{border:1px solid var(--line);border-radius:16px;padding:24px;background:var(--surface)}
.hero .lab{font-size:.8rem;color:var(--ink3)}.hero .cls{font-size:2.1rem;font-weight:600;margin:2px 0 10px}
.hero .conf{font-variant-numeric:tabular-nums;font-size:.95rem;color:var(--ink2);margin-bottom:8px}
.stTabs [data-baseweb=tab]{font-weight:500}
/* ---- responsive: tablet / phone ---- */
@media (max-width: 900px){
 .block-container{padding:16px 16px 40px}
 div[data-testid=stHorizontalBlock]{flex-wrap:wrap!important;gap:12px!important}
 div[data-testid=stColumn]{min-width:calc(50% - 12px)!important;flex:1 1 calc(50% - 12px)!important}
 .card{padding:16px}.card .v{font-size:1.6rem}
 .hero{padding:18px}.hero .cls{font-size:1.7rem}
 h1{font-size:1.3rem!important}
 .stTabs [data-baseweb=tab-list]{overflow-x:auto;flex-wrap:nowrap}
 [data-testid=stDataFrame]{max-width:100%;overflow-x:auto}
}
@media (max-width: 560px){
 div[data-testid=stColumn]{min-width:100%!important;flex:1 1 100%!important}
 .block-container{padding:12px 12px 32px}
 .stButton>button,.stDownloadButton>button{width:100%;min-height:44px}
 [data-testid=stMetricValue]{font-size:1.35rem}
 .sub{margin-bottom:14px}
}
@media (prefers-color-scheme: dark){
 :root{--ink:#e7e9ee;--ink2:#a6adba;--ink3:#8b93a1;--line:rgba(255,255,255,.10);--surface:#1a1e26;--warn:#f0b48c;--warnbg:#2a1f18}
 .chip.accent{color:#9db8ff;background:rgba(96,140,255,.16);border-color:rgba(96,140,255,.35)}
 .bar>i{background:#5b8def}
}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ API helpers
def api(method, path, **kw):
    try:
        r = httpx.request(method, API + path, timeout=kw.pop("timeout", 120), **kw)
    except httpx.HTTPError as e:
        st.error(f"Cannot reach the API at {API}: {e}. Start it with `uvicorn medvision.api.main:app`.")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        return None, detail
    return r, None


@st.cache_data(ttl=5)
def get_json(path):
    r, err = api("GET", path)
    return r.json() if r is not None else None


def b64img(s):
    return Image.open(io.BytesIO(base64.b64decode(s)))


def label(m):
    return LABELS.get(m, m)


tasks_info = get_json("/tasks")
TASKS = tasks_info["tasks"]
ready_tasks = [t for t, v in TASKS.items() if v["models"]]

def page_header(title, sub=""):
    st.title(title)
    if sub:
        st.markdown(f"<div class='sub'>{sub}</div>", unsafe_allow_html=True)


def chip(text, kind=""):
    return f"<span class='chip {kind}'>{text}</span>"


st.sidebar.markdown("<div class='brand'><b>MedVision AI</b><span>Medical image analysis, research prototype</span></div>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", ["Dashboard", "Image Analysis", "Model Comparison", "Explainability",
                                     "Reporting", "History & Reports", "Monitoring", "Research", "Training"])
st.sidebar.markdown(f"<div class='note'>{DISCLAIMER}</div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='credit'>Design and Developed by <b>Kaifi</b></div>", unsafe_allow_html=True)


def pick_task(key, only_ready=True):
    opts = ready_tasks if only_ready else list(TASKS)
    if not opts:
        st.warning("No trained models yet. Use the **Training** page or `python scripts/train_all.py`.")
        st.stop()
    return st.selectbox("Imaging task / dataset", opts, format_func=lambda t: TASKS[t]["title"], key=key)


# ================================================================== Dashboard
if page == "Dashboard":
    page_header("Dashboard", "Held-out performance, recent activity and model health")
    s = get_json("/stats")
    c = st.columns(4)
    c[0].metric("Images analysed", s["total"])
    best = s["best_test_performance"]
    if best:
        top = max(best.items(), key=lambda kv: kv[1]["accuracy"])
        c[1].metric("Best held-out accuracy", f"{top[1]['accuracy']:.1%}", f"{TASKS[top[0]]['title']}, {label(top[1]['model'])}", delta_color="off", delta_arrow="off")
    c[2].metric("Low-confidence rate", "-" if s["low_confidence_rate"] is None else f"{s['low_confidence_rate']:.0%}")
    c[3].metric("OOD flag rate", "-" if s["ood_rate"] is None else f"{s['ood_rate']:.0%}")

    st.subheader("Tasks")
    if best:
        cols = st.columns(len(best))
        for col, (t, v) in zip(cols, best.items()):
            col.markdown(f"""<div class='card'><div class='t'>{TASKS[t]['title']}</div>
<div class='v'>{v['accuracy']:.1%}</div><div class='m'>test accuracy &middot; AUC {v['roc_auc']:.3f} &middot; n={v['n_test']}</div>
<div class='bar'><i style='width:{v['accuracy'] * 100:.1f}%'></i></div>
<div style='margin-top:12px'>{chip(label(v['model']), 'accent')}{chip(str(len(TASKS[t]['models'])) + ' models')}</div></div>""", unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Classification distribution")
        if s["distribution"]:
            d = pd.DataFrame(s["distribution"])
            d["task"] = d["task"].map(lambda t: TASKS[t]["title"])
            st.plotly_chart(px.bar(d, x="pred_class", y="count", color="task", barmode="group", color_discrete_sequence=["#1d4ed8", "#6b7280", "#9ca3af", "#c9ced6"], template="plotly_white").update_layout(height=330, margin=dict(t=10)), width="stretch")
        else:
            st.info("No analyses yet - upload an image on the **Image Analysis** page.")
    with right:
        st.subheader("Recent analyses")
        h = get_json("/history?limit=8")["items"]
        if h:
            st.dataframe(pd.DataFrame([{"#": i["id"], "When": i["created_at"].replace("T", " "), "Task": i["task"], "Result": i["pred_class"],
                                        "Conf.": f"{i['confidence']:.0%}", "Flags": ("OOD " if i["is_ood"] else "") + ("LOW" if i["low_confidence"] else "")} for i in h]),
                         hide_index=True, width="stretch")

# ================================================================== Image Analysis
elif page == "Image Analysis":
    page_header("Image analysis", "Upload a scan to classify it and see what influenced the prediction")
    task = pick_task("an_task")
    models = TASKS[task]["models"]
    c1, c2, c3 = st.columns([2, 1, 1])
    model = c2.selectbox("Model", models, format_func=label)
    mc = c3.slider("MC-dropout samples", 0, 50, 20, help="Monte-Carlo dropout passes used for uncertainty estimates.")
    use_tta = st.checkbox("Test-time augmentation (average over small rotations/zooms; flags unstable predictions)", value=True)
    up = c1.file_uploader("Drag & drop a JPG / JPEG / PNG image", type=["jpg", "jpeg", "png"])
    if up is not None:
        st.image(up, caption="Preview", width=240)
        if st.button("Analyse", type="primary"):
            with st.spinner("Running model + Grad-CAM++ ..."):
                r, err = api("POST", "/predict", files={"file": (up.name, up.getvalue())},
                             data={"task": task, "model": model, "explain": "true", "mc_samples": str(mc), "tta": str(use_tta).lower()})
            if err:
                st.error(f"Image rejected / failed: {err}")
            else:
                st.session_state["last"] = r.json()
    res = st.session_state.get("last")
    if res and res["task"] == task:
        st.divider()
        cls = TASKS[task]["classes"]
        a, b = st.columns([1, 1])
        with a:
            flags = ((chip("Possible out-of-distribution", "warn") if res["is_ood"] else "")
                     + (chip("Low confidence", "warn") if res["low_confidence"] else "")
                     + (chip("Unstable under augmentation", "warn") if res.get("tta_agreement") is not None and res["tta_agreement"] < 0.8 else ""))
            st.markdown(f"""<div class='hero'><div class='lab'>Predicted class &middot; {label(res['model'])}</div>
<div class='cls'>{res['pred_class']}</div><div class='conf'>{res['confidence']:.1%} confidence</div>
<div class='bar'><i style='width:{res['confidence'] * 100:.1f}%'></i></div><div style='margin-top:14px'>{flags or chip('No warnings')}</div></div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            st.plotly_chart(plots.prob_bar_fig(res["probabilities"], res["pred_class"]), width="stretch")
            st.caption(f"Model: {label(res['model'])} · version `{res['model_version']}` · entropy {res['entropy']:.3f}"
                       + (f" · epistemic {res['epistemic_uncertainty']:.3f}" if res.get("epistemic_uncertainty") is not None else "")
                       + f" · OOD score {res['ood_score']:.1f} (flag > {res['ood_threshold']:.1f})")
            if not res["warnings"]:
                st.markdown("<div class='ok'>No uncertainty or validation warnings.</div>", unsafe_allow_html=True)
            for w in res["warnings"]:
                st.markdown(f"<div class='warn'>{w}</div>", unsafe_allow_html=True)
        with b:
            st.subheader("Grad-CAM++ explanation")
            i1, i2, i3 = st.columns(3)
            i1.image(b64img(res["original_png"]), caption="Original", width="stretch")
            i2.image(b64img(res["preprocessed_png"]), caption="Model input", width="stretch")
            if res["overlay_png"]:
                i3.image(b64img(res["overlay_png"]), caption="Heatmap overlay", width="stretch")
            st.markdown(f"<div class='note'>{res['explanation_note']}</div>", unsafe_allow_html=True)
        st.subheader("Clinician feedback (optional - powers live monitoring)")
        f1, f2 = st.columns([1, 2])
        tl = f1.selectbox("Confirmed class", ["(unknown)"] + cls, key="fb_cls")
        note = f2.text_input("Notes")
        if st.button("Save feedback"):
            _, err = api("POST", f"/history/{res['analysis_id']}/feedback", json={"true_label": None if tl == "(unknown)" else tl, "notes": note or None})
            st.success("Saved") if not err else st.error(err)
        rep, err = api("GET", f"/report/{res['analysis_id']}.pdf")
        if rep is not None:
            st.download_button("Download PDF report", rep.content, file_name=f"medvision_report_{res['analysis_id']}.pdf", mime="application/pdf")
        st.caption(f"Analysis id #{res['analysis_id']} - open it on the Explainability page for SHAP and LIME.")

    if up is not None:
        with st.expander("Compare all trained models on this image"):
            if st.button("Run all models"):
                r, err = api("POST", "/compare", files={"file": (up.name, up.getvalue())}, data={"task": task}, timeout=300)
                if err:
                    st.error(err)
                else:
                    j = r.json()
                    rows = [{"Model": label(x["model"]), "Prediction": x["pred_class"], "Confidence": x["confidence"], "OOD": x["is_ood"]} for x in j["results"]]
                    rows.append({"Model": "Ensemble (soft vote)", "Prediction": j["ensemble"]["pred_class"], "Confidence": j["ensemble"]["confidence"], "OOD": ""})
                    st.dataframe(pd.DataFrame(rows).style.format({"Confidence": "{:.1%}"}), hide_index=True, width="stretch")
                    if j["disagreement"]:
                        st.markdown("<div class='warn'>Models disagree on this image. Do not rely on any single prediction.</div>", unsafe_allow_html=True)

# ================================================================== Model Comparison
elif page == "Model Comparison":
    page_header("Model comparison", "Identical splits and evaluation for every architecture")
    task = pick_task("mc_task")
    M = get_json(f"/metrics/{task}")
    classes = M["classes"]
    models = {m: v for m, v in M["models"].items()}
    if not models:
        st.info("No evaluated models.")
        st.stop()
    st.caption("All models were trained and evaluated on identical train/validation/test splits. "
               + next(iter(models.values()))["metrics"].get("split_note", ""))
    rows = []
    for m, v in models.items():
        t = v["metrics"].get("test", v["metrics"])
        rows.append(dict(model=m, **{k: t[k] for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "avg_precision", "ece", "brier")},
                         ci95=t.get("ci95", {}), params=v["metrics"].get("params"), seconds=v["metrics"].get("train_seconds")))
    tbl = pd.DataFrame([{**{"Model": label(r["model"])}, "Accuracy": r["accuracy"], "Precision": r["precision"], "Sensitivity": r["recall"],
                         "Specificity": r["specificity"], "F1": r["f1"], "ROC-AUC": r["roc_auc"], "PR-AUC": r["avg_precision"],
                         "ECE": r["ece"], "Brier": r["brier"], "AUC 95% CI": (f"{r['ci95']['roc_auc'][0]:.3f}-{r['ci95']['roc_auc'][1]:.3f}" if "roc_auc" in r["ci95"] else ""),
                         "Params (M)": (r["params"] or 0) / 1e6, "Train s": r["seconds"]} for r in rows])
    only_single = {m: v["metrics"].get("test", v["metrics"]) for m, v in models.items()}
    hist = {m: v["history"] for m, v in models.items() if v.get("history")}
    t_over, t_curves, t_conf, t_cal = st.tabs(["Overview", "ROC and training", "Confusion matrices", "Calibration"])
    fmt3 = {c: "{:.3f}" for c in ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "ROC-AUC", "PR-AUC", "ECE", "Brier"]}
    with t_over:
        st.dataframe(tbl.style.format(fmt3 | {"Params (M)": "{:.2f}", "Train s": "{:.0f}"}, na_rep="-")
                     .highlight_max(subset=["Accuracy", "F1", "ROC-AUC"], color="rgba(29,78,216,.18)"), hide_index=True, width="stretch")
        st.plotly_chart(plots.metric_bars_fig(rows), width="stretch")
    with t_curves:
        st.plotly_chart(plots.roc_pr_fig(only_single, classes, 1 if len(classes) == 2 else None), width="stretch")
        if hist:
            st.subheader("Training curves")
            st.plotly_chart(plots.training_curves_fig(hist), width="stretch")
    with t_conf:
        cols = st.columns(3)
        for i, (m, t) in enumerate(only_single.items()):
            cols[i % 3].plotly_chart(plots.confusion_fig(t["confusion_matrix"], classes, label(m)), width="stretch")
        pc = [{"Model": label(m), "Class": classes[int(k)], "Sensitivity": v["sensitivity"], "Specificity": v["specificity"],
               "F1": v["f1"], "Support": v["support"]} for m, t in only_single.items() for k, v in t["per_class"].items()]
        st.subheader("Per-class sensitivity and specificity")
        st.dataframe(pd.DataFrame(pc).style.format({"Sensitivity": "{:.3f}", "Specificity": "{:.3f}", "F1": "{:.3f}"}), hide_index=True, width="stretch")
    with t_cal:
        st.plotly_chart(plots.reliability_fig({m: t["reliability"] for m, t in only_single.items()}), width="stretch")
        st.caption("ECE is expected calibration error (lower is better). Temperature scaling was fitted on the validation split only.")
        st.caption("Subgroup analysis (age, sex, scanner) needs per-image metadata, which the bundled public datasets lack; "
                   "`medvision.metrics.subgroup_metrics` is provided for datasets that have it.")

# ================================================================== Explainability
elif page == "Explainability":
    page_header("Explainability", "Grad-CAM, Grad-CAM++, SHAP and LIME for a saved analysis")
    st.markdown(f"<div class='note'>{DISCLAIMER}</div>", unsafe_allow_html=True)
    items = get_json("/history?limit=100")["items"]
    if not items:
        st.info("Analyse an image first.")
        st.stop()
    default = next((i for i, x in enumerate(items) if x["id"] == st.session_state.get("last", {}).get("analysis_id")), 0)
    sel = st.selectbox("Analysis", items, index=default, format_func=lambda x: f"#{x['id']} · {x['filename']} · {x['task']} → {x['pred_class']} ({x['confidence']:.0%})")
    c1, c2 = st.columns(2)
    methods = c1.multiselect("Methods", ["gradcam", "gradcampp", "shap", "lime"], default=["gradcam", "gradcampp", "shap", "lime"],
                             format_func={"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "shap": "SHAP", "lime": "LIME"}.get)
    lime_n = c2.slider("LIME samples", 100, 1500, 400, 100)
    if st.button("Explain", type="primary") and methods:
        with st.spinner("Computing explanations (SHAP / LIME can take a little while on CPU)..."):
            r, err = api("GET", f"/explain/{sel['id']}", params={"methods": ",".join(methods), "lime_samples": lime_n}, timeout=600)
        if err:
            st.error(err)
        else:
            st.session_state["xai"] = r.json()
    x = st.session_state.get("xai")
    if x and x["analysis_id"] == sel["id"]:
        st.caption(f"Explaining the predicted class: **{x['explained_class']}**. Warm = pixels that pushed the model toward this class.")
        names = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "shap": "SHAP", "lime": "LIME"}
        cols = st.columns(1 + len(x["methods"]))
        cols[0].image(b64img(x["original_png"]), caption="Original", width="stretch")
        for col, (m, v) in zip(cols[1:], x["methods"].items()):
            col.image(b64img(v["overlay_png"]), caption=f"{names[m]} overlay", width="stretch")
        with st.expander("Raw heatmaps (side by side)"):
            cols = st.columns(len(x["methods"]))
            for col, (m, v) in zip(cols, x["methods"].items()):
                col.image(b64img(v["heatmap_png"]), caption=names[m], width="stretch")
        st.markdown(f"<div class='note'>{x['note']} Methods can disagree; see the Research page for a quantitative consistency analysis.</div>", unsafe_allow_html=True)

# ================================================================== History & Reports
elif page == "Reporting":
    import reporting_page
    reporting_page.render(api, page_header, chip)

elif page == "History & Reports":
    page_header("History and reports", "Every analysis, with downloadable PDF reports")
    items = get_json("/history?limit=200")["items"]
    if not items:
        st.info("No analyses yet.")
        st.stop()
    df = pd.DataFrame(items)
    st.dataframe(df[["id", "created_at", "filename", "task", "model", "pred_class", "confidence", "is_ood", "low_confidence", "true_label"]]
                 .style.format({"confidence": "{:.1%}"}), hide_index=True, width="stretch")
    sel = st.selectbox("Open analysis", items, format_func=lambda x: f"#{x['id']} · {x['filename']} · {x['pred_class']}")
    r, err = api("GET", f"/history/{sel['id']}")
    if r is not None:
        d = r.json()
        c1, c2 = st.columns(2)
        if d["original_png"]:
            c1.image(b64img(d["original_png"]), caption="Original")
        if d["overlay_png"]:
            c2.image(b64img(d["overlay_png"]), caption="Grad-CAM++ overlay (model explanation)")
        st.json({k: d[k] for k in ("model", "model_version", "pred_class", "confidence", "probabilities", "warnings", "true_label")})
        pdf, e2 = api("GET", f"/report/{sel['id']}.pdf")
        if pdf is not None:
            st.download_button("Download PDF report", pdf.content, file_name=f"medvision_report_{sel['id']}.pdf", mime="application/pdf")
        if st.button("Delete this analysis"):
            api("DELETE", f"/history/{sel['id']}")
            st.cache_data.clear()
            st.rerun()

# ================================================================== Monitoring
elif page == "Monitoring":
    page_header("Model monitoring", "Confidence drift, out-of-distribution rate and live accuracy from feedback")
    s = get_json("/stats")
    c = st.columns(4)
    c[0].metric("Predictions logged", s["total"])
    c[1].metric("Mean confidence", "-" if s["mean_confidence"] is None else f"{s['mean_confidence']:.1%}")
    c[2].metric("OOD rate", "-" if s["ood_rate"] is None else f"{s['ood_rate']:.1%}")
    c[3].metric("Live accuracy (feedback)", "-" if s["live_accuracy"] is None else f"{s['live_accuracy']:.1%}", f"n={s['feedback_n']}", delta_color="off", delta_arrow="off")
    tl = pd.DataFrame(s["timeline"])
    if len(tl):
        tl["t"] = pd.to_datetime(tl["t"])
        tl["rolling_conf"] = tl["confidence"].rolling(10, min_periods=1).mean()
        fig = go.Figure()
        fig.add_scatter(x=tl["t"], y=tl["confidence"], mode="markers", name="confidence", marker=dict(color=tl["is_ood"].map({True: "#8a3b12", False: "#1d4ed8"})))
        fig.add_scatter(x=tl["t"], y=tl["rolling_conf"], name="rolling mean (10)")
        fig.update_layout(title="Prediction confidence over time (brown = OOD flagged)", height=380, yaxis=dict(range=[0, 1.02]))
        st.plotly_chart(fig, width="stretch")
        st.caption("A sustained fall in confidence or rise in the OOD rate suggests input drift (new scanner, protocol or population). "
                   "Live accuracy uses clinician feedback entered on the analysis page.")
    else:
        st.info("No predictions logged yet.")
    st.subheader("Reference (held-out) calibration")
    for t in ready_tasks:
        M = get_json(f"/metrics/{t}")["models"]
        st.write(f"**{TASKS[t]['title']}**: " + " · ".join(f"{label(m)} ECE {v['metrics']['test']['ece']:.3f}" for m, v in M.items() if "test" in v["metrics"]))

# ================================================================== Research
elif page == "Research":
    page_header("Research", "Ensembles, robustness, external validation, explainability consistency")
    task = pick_task("rs_task")
    R = get_json(f"/metrics/{task}")["research"]
    if not R:
        st.info(f"No research results for this task yet. Run: `python scripts/run_research.py --task {task} --sections ensemble robustness ood consistency`")
        st.stop()
    st.caption(f"Primary model for robustness / OOD / consistency: **{label(R['model'])}**")
    if "ensemble" in R:
        e = R["ensemble"]
        st.subheader("Ensemble (soft voting)")
        st.write(f"Members: {', '.join(label(m) for m in e['members'])} - accuracy **{e['accuracy']:.3f}**, ROC-AUC **{e['roc_auc']:.3f}**, F1 {e['f1']:.3f}, ECE {e['ece']:.3f}")
    if "corruption" in R:
        st.subheader("Robustness to image corruptions (accuracy)")
        rows = [{"corruption": k, "level 1": v[0], "level 2": v[1], "level 3": v[2]} for k, v in R["corruption"].items() if k != "clean"]
        st.dataframe(pd.DataFrame(rows).style.format({"level 1": "{:.3f}", "level 2": "{:.3f}", "level 3": "{:.3f}"}), hide_index=True)
        st.caption(f"Clean accuracy on this subset: {R['corruption']['clean']:.3f}")
    if "adversarial" in R:
        st.subheader("Adversarial robustness (L∞ attacks, accuracy vs ε)")
        a = pd.DataFrame(R["adversarial"]).T
        st.dataframe(a.style.format("{:.3f}"))
    if "ood_auroc" in R:
        st.subheader("OOD detection AUROC (Mahalanobis feature distance)")
        st.dataframe(pd.DataFrame([{"OOD source": k, "AUROC": v} for k, v in R["ood_auroc"].items()]).style.format({"AUROC": "{:.3f}"}), hide_index=True)
    if "external_validation" in R:
        ev = R["external_validation"]
        st.subheader(f"External validation: {ev['dataset']} (n={ev['n']})")
        st.dataframe(pd.DataFrame([{"Model": label(m), "Internal AUC": v["internal_auc"], "External AUC": v["external_auc"], "External acc": v["external_acc"],
                                    "Ext. sensitivity": v["external_sensitivity"], "Ext. specificity": v["external_specificity"], "Ext. ECE": v["external_ece"]}
                                   for m, v in ev["models"].items()]).style.format(precision=3), hide_index=True)
        st.caption("Different hospital / population / acquisition protocol: the AUC drop quantifies how poorly the model generalises.")
    if "explainability_consistency" in R:
        ec = R["explainability_consistency"]
        st.subheader("Explainability consistency")
        st.write("Mean pairwise Spearman correlation of heatmaps between methods:")
        st.dataframe(pd.DataFrame({"Spearman ρ": ec["method_agreement"]["spearman"], "Top-20% IoU": ec["method_agreement"]["top20_iou"]}).style.format("{:.3f}"))
        st.write("Stability under imperceptible noise (σ=3):", ec["stability"])
        st.write("Cross-architecture agreement (Grad-CAM++):", ec["cross_model"])
        if "deletion_faithfulness" in ec:
            st.write("Faithfulness (probability drop when the top-20% highlighted pixels are occluded, vs random occlusion):")
            st.dataframe(pd.DataFrame(ec["deletion_faithfulness"]).T.style.format(precision=3))
    if "federated" in R:
        st.subheader("Federated learning simulation (FedAvg)")
        fig = go.Figure()
        for k, v in R["federated"].items():
            fig.add_scatter(x=[h["round"] for h in v["history"]], y=[h["roc_auc"] for h in v["history"]], name=k)
        fig.update_layout(xaxis_title="Communication round", yaxis_title="Global test ROC-AUC", height=330)
        st.plotly_chart(fig, width="stretch")
    if "ssl" in R:
        st.subheader("Self-supervised (SimCLR) pre-training vs scratch, with scarce labels")
        st.dataframe(pd.DataFrame([{"Label fraction": r["label_fraction"], "# labels": r["ssl"]["n_labelled"], "SSL acc": r["ssl"]["accuracy"], "Scratch acc": r["scratch"]["accuracy"],
                                    "SSL AUC": r["ssl"]["roc_auc"], "Scratch AUC": r["scratch"]["roc_auc"]} for r in R["ssl"]["results"]]).style.format(precision=3), hide_index=True)

# ================================================================== Training
elif page == "Training":
    page_header("Training", "Choose a dataset and train models in the background")
    task = pick_task("tr_task", only_ready=False)
    info = TASKS[task]
    st.write(f"**Source:** {info['origin']}  ·  **Classes:** {', '.join(info['classes'])}")
    if not info["dataset_available"]:
        st.warning("Dataset not on disk. Run `python scripts/download_data.py --task " + task + "` first.")
    models = st.multiselect("Models to train", [m for m in LABELS if m not in ("ensemble", "biomedclip", "mobilenet_v2_adv")], default=["custom_cnn", "resnet50"], format_func=label)
    c = st.columns(4)
    epochs = c[0].number_input("Epochs", 1, 60, 5)
    size = c[1].selectbox("Image size", [64, 128], help="Must match the cached dataset size; 64 is the CPU-friendly default.")
    cap = c[2].number_input("Max train images (0 = all)", 0, 100000, 0)
    pre = c[3].checkbox("ImageNet pretrained", True)
    if st.button("Start training", type="primary", disabled=not (models and info["dataset_available"])):
        r, err = api("POST", "/train", json=dict(task=task, models=models, epochs=int(epochs), size=int(size), max_train=int(cap) or None, pretrained=pre))
        st.error(err) if err else st.success("Training started in the background.")
    j = get_json("/train/status")
    st.write(f"Job state: **{j['state']}**" + (f" (current model: {label(j['current'])})" if j.get("current") and j["state"] == "running" else ""))
    if j["error"]:
        st.error(j["error"])
    if j["log"]:
        st.dataframe(pd.DataFrame(j["log"])[["task", "model", "epoch", "epochs", "train_loss", "train_acc", "val_loss", "val_acc", "val_auc"]].style.format(precision=3), hide_index=True)
    if j["state"] == "running":
        time.sleep(4)
        st.cache_data.clear()
        st.rerun()
