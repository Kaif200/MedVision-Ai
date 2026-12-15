"""PDF analysis report (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from .config import DISCLAIMER, MODEL_LABELS, task_cfg  # noqa: E402


def _prob_chart(probs: dict, pred: str) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(5.2, 0.5 + 0.45 * len(probs)))
    names, vals = list(probs), list(probs.values())
    ax.barh(names, vals, color=["#c0392b" if n == pred else "#7f8c8d" for n in names])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(min(v + 0.01, 0.88), i, f"{v:.1%}", va="center", fontsize=8)
    ax.set_xlabel("Probability")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def build_pdf(analysis: dict, original_png: bytes, overlay_png: bytes | None, model_metrics: dict | None = None,
              extra_overlays: dict[str, bytes] | None = None) -> bytes:
    """analysis: dict from db.to_dict(). Images are PNG bytes."""
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8, leading=10)
    warn = ParagraphStyle("warn", parent=ss["BodyText"], textColor=colors.HexColor("#8a1c1c"), fontSize=9)
    box = ParagraphStyle("box", parent=ss["BodyText"], fontSize=8, leading=10, backColor=colors.HexColor("#fff4e5"),
                         borderColor=colors.HexColor("#e67e22"), borderWidth=0.8, borderPadding=6)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title=f"MedVision AI report #{analysis['id']}")
    cfg = task_cfg(analysis["task"])
    st = [Paragraph("MedVision AI - Image Analysis Report", ss["Title"]),
          Paragraph("Design and Developed by Kaifi", small), Spacer(1, 6),
          Paragraph(DISCLAIMER, box), Spacer(1, 10)]
    rows = [["Report ID", f"#{analysis['id']}"], ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M")],
            ["Analysed", analysis["created_at"]], ["File", analysis["filename"]], ["Task", cfg["title"]],
            ["Model", MODEL_LABELS.get(analysis["model"], analysis["model"])],
            ["Model version", analysis["model_version"]],
            ["Predicted class", analysis["pred_class"]], ["Confidence", f"{analysis['confidence']:.1%}"],
            ["Predictive entropy", f"{analysis['entropy']:.3f}"],
            ["Out-of-distribution flag", "YES" if analysis["is_ood"] else "no"]]
    t = Table(rows, colWidths=[5 * cm, 11 * cm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    st += [t, Spacer(1, 8)]
    if analysis["warnings"]:
        st.append(Paragraph("<b>Warnings</b>", ss["Heading3"]))
        st += [Paragraph(f"&bull; {w}", warn) for w in analysis["warnings"]]
    st += [Paragraph("Class probabilities", ss["Heading3"]),
           Image(_prob_chart(analysis["probabilities"], analysis["pred_class"]), width=11 * cm,
                 height=(1.2 + 0.9 * len(analysis["probabilities"])) * 0.9 * cm)]
    st.append(Paragraph("Explainability (model explanation, not disease localisation)", ss["Heading3"]))
    imgs = [("Original", original_png)]
    if overlay_png:
        imgs.append(("Grad-CAM++ overlay", overlay_png))
    for k, v in (extra_overlays or {}).items():
        imgs.append((k, v))
    cell = []
    for title, b in imgs[:4]:
        cell.append([Image(io.BytesIO(b), width=4 * cm, height=4 * cm), Paragraph(title, small)])
    st.append(Table([[c[0] for c in cell], [c[1] for c in cell]]))
    st.append(Paragraph("Warm colours mark pixels that most increased the model's score for the predicted class. "
                        "They indicate what the <i>model</i> relied on and may reflect artefacts or shortcuts; they are "
                        "not confirmed lesion locations.", small))
    if model_metrics:
        t_ = model_metrics.get("test", {})
        ci = t_.get("ci95", {})
        fmt = lambda k: f"{t_[k]:.3f}" + (f" [{ci[k][0]:.3f}-{ci[k][1]:.3f}]" if k in ci else "")
        st += [Paragraph("Model performance on held-out test data", ss["Heading3"]),
               Paragraph(f"n={t_.get('n')} | accuracy {fmt('accuracy')} | sensitivity {fmt('recall')} | "
                         f"specificity {fmt('specificity')} | ROC-AUC {fmt('roc_auc')} | ECE {t_.get('ece', 0):.3f}. "
                         "Brackets: 95% bootstrap CI. Split note: " + model_metrics.get("split_note", ""), small)]
    st += [Spacer(1, 10), Paragraph("<b>Evaluation disclaimer.</b> " + DISCLAIMER, small)]
    st += [Spacer(1, 6), Paragraph("Design and Developed by Kaifi", small)]
    doc.build(st)
    return buf.getvalue()
