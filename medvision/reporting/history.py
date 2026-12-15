"""Patient-history ingestion: prior reports, referrals, clinical notes, discharge summaries.

Every extracted item keeps its source file and date. Documents are linked to the study's patient by patient id when the
document states one; items that name a *different* patient are excluded and flagged (wrong-patient protection).
Extraction is rule-based and offline (see nlp.py) - an on-premise LLM could be plugged in behind ``extract_items`` without
changing the data model.
"""
from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass, field
from datetime import date

from .nlp import Mention, extract_mentions, is_critical, split_sentences

MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
CONTEXT_TERMS = {
    "symptom": ["headache", "seizure", "convulsion", "vomiting", "weakness", "numbness", "dizziness", "vertigo", "confusion",
                "loss of consciousness", "visual disturbance", "diplopia", "slurred speech", "aphasia", "fever", "neck stiffness",
                "memory loss", "gait disturbance", "altered sensorium", "drowsiness"],
    "risk / comorbidity": ["hypertension", "diabetes", "atrial fibrillation", "anticoagulant", "warfarin", "aspirin", "smoker",
                           "malignancy", "carcinoma", "cancer", "hiv", "immunosuppressed", "tuberculosis", "pregnan"],
    "trauma / surgery": ["trauma", "fall", "road traffic accident", "rta", "head injury", "craniotomy", "resection", "shunt", "radiotherapy",
                         "chemotherapy", "surgery"],
}


@dataclass
class HistoryItem:
    source: str                       # file name (+ section if a file holds several dated entries)
    date: str | None                  # ISO yyyy-mm-dd when known
    doc_type: str
    text: str
    patient_id: str | None = None
    linked: bool = True
    link_note: str = ""
    mentions: list[dict] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    critical: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------ text extraction
def read_text(name: str, data: bytes) -> str:
    low = name.lower()
    if low.endswith(".pdf"):
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in r.pages)
    if low.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    for enc in ("utf-8", "utf-16", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# ------------------------------------------------------------------------------------------ dates
_DATE_PATTERNS = [
    (re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)"), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r"(?<!\d)(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})(?!\d)"), lambda m: (int(m[3]), int(m[2]), int(m[1]))),  # Indian dd/mm/yyyy
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3})[a-z]*\.?,?\s+(\d{4})\b"), lambda m: (int(m[3]), MONTHS.get(m[2].lower()[:3], 0), int(m[1]))),
    (re.compile(r"\b([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"), lambda m: (int(m[3]), MONTHS.get(m[1].lower()[:3], 0), int(m[2]))),
]


def find_dates(text: str) -> list[tuple[int, int, str]]:
    """[(start, end, iso)] for every valid date in text."""
    out = []
    for rx, conv in _DATE_PATTERNS:
        for m in rx.finditer(text):
            try:
                y, mo, d = conv(m)
                out.append((m.start(), m.end(), date(y, mo, d).isoformat()))
            except (ValueError, KeyError):
                continue
    return sorted(out)


# ------------------------------------------------------------------------------------------ classification
def classify(text: str, name: str = "") -> str:
    t = (name + " " + text[:1500]).lower()
    if "discharge" in t:
        return "discharge summary"
    if re.search(r"\b(referr?al|referred by|clinical question|reason for referral|request(ed)? for)\b", t):
        return "referral"
    if re.search(r"\b(impression|findings|technique)\b", t) and re.search(r"\b(ct|mri|mr |scan|radiolog)", t):
        return "radiology report"
    return "clinical note"


_PID_RE = re.compile(r"\b(?:patient\s*id|uhid|mrn|pid|reg(?:istration)?\s*(?:no|number))\s*[:#\-]?\s*([A-Za-z0-9\-/]+)", re.I)


def find_patient_id(text: str) -> str | None:
    m = _PID_RE.search(text)
    return m.group(1).strip().strip(".,;") if m else None


def _split_entries(text: str) -> list[tuple[str | None, str]]:
    """A note file may hold several dated entries (a date at the start of a line). Returns [(iso_date, text)]."""
    lines = text.splitlines()
    starts = []
    for i, ln in enumerate(lines):
        ds = find_dates(ln[:40])
        if ds and ds[0][0] <= 3 and len(ln.strip()) <= 200 and re.match(r"^\W*(date[d]?\s*[:\-]?\s*)?\W*\d", ln.strip(), re.I) is not None:
            starts.append((i, ds[0][2]))
    if len(starts) >= 2:
        out = []
        for k, (i, d) in enumerate(starts):
            j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
            out.append((d, "\n".join(lines[i:j]).strip()))
        return out
    return [(None, text)]


def _doc_date(text: str, name: str) -> str | None:
    head = text[:600]
    m = re.search(r"\b(?:date(?:d)?|reported on|study date|exam date)\s*[:\-]?\s*(.{6,30})", head, re.I)
    if m:
        ds = find_dates(m.group(1))
        if ds:
            return ds[0][2]
    ds = find_dates(head)
    if ds:
        return ds[0][2]
    ds = find_dates(name)
    return ds[0][2] if ds else None


def _context(text: str) -> dict:
    low = text.lower()
    out = {}
    for k, terms in CONTEXT_TERMS.items():
        hits = []
        for t in terms:
            for m in re.finditer(r"\b" + re.escape(t), low):
                pre = low[max(0, m.start() - 30): m.start()]
                if re.search(r"\b(no|denies|without|nil|negative for)\b[^.]*$", pre):
                    continue
                hits.append(t)
                break
        if hits:
            out[k] = sorted(set(hits))
    return out


# ------------------------------------------------------------------------------------------ main API
def extract_items(files: list[tuple[str, bytes]] | list[tuple[str, str]], patient_id: str | None = None) -> list[HistoryItem]:
    items: list[HistoryItem] = []
    for name, payload in files:
        text = payload if isinstance(payload, str) else read_text(name, payload)
        text = text.replace("\r\n", "\n").strip()
        if not text:
            continue
        doc_pid = find_patient_id(text)
        base_type = classify(text, name)
        base_date = _doc_date(text, name)
        entries = _split_entries(text) if base_type == "clinical note" else [(None, text)]
        for k, (d, body) in enumerate(entries):
            ms: list[Mention] = extract_mentions(body)
            it = HistoryItem(source=name if len(entries) == 1 else f"{name} (entry {k + 1})", date=d or base_date, doc_type=base_type, text=body,
                             patient_id=doc_pid, mentions=[m.as_dict() for m in ms], context=_context(body),
                             critical=sorted({m.finding for m in ms if not m.negated and is_critical(m.finding)}))
            if patient_id and doc_pid and doc_pid.lower() != str(patient_id).lower():
                it.linked, it.link_note = False, f"Document states patient id {doc_pid}, study is {patient_id}: excluded from the draft."
            elif patient_id and not doc_pid:
                it.link_note = "No patient id in document: linked by upload only - please confirm."
            items.append(it)
    items.sort(key=lambda x: (x.date or "0000"), reverse=True)
    return items


def relevant_summary(items: list[HistoryItem]) -> dict:
    """Condense linked items into structured, source-attributed history for the draft."""
    linked = [i for i in items if i.linked]
    ctx: dict[str, list[dict]] = {}
    for it in linked:
        for k, terms in it.context.items():
            for t in terms:
                ctx.setdefault(k, []).append(dict(term=t, source=it.source, date=it.date))
    priors = []
    for it in linked:
        if it.doc_type == "radiology report":
            affirmed = [m for m in it.mentions if not m["negated"]]
            priors.append(dict(source=it.source, date=it.date, findings=affirmed,
                               negatives=[m for m in it.mentions if m["negated"]], text=it.text))
    reason = None
    for it in linked:
        if it.doc_type == "referral":
            body = it.text
            m = re.search(r"clinical (?:question|details?|history)\s*[:\-]\s*(.+)", body, re.I | re.S)
            if m:
                body = m.group(1)
            else:
                body = "\n".join(ln for ln in body.splitlines() if not re.match(r"\s*(patient id|uhid|mrn|referral|referred by|date)\b", ln, re.I))
            sents = split_sentences(body)
            reason = dict(text=" ".join(sents[:3]), source=it.source, date=it.date)
            break
    return dict(context=ctx, prior_studies=priors, reason_for_study=reason,
                excluded=[dict(source=i.source, note=i.link_note) for i in items if not i.linked],
                n_items=len(items), n_linked=len(linked))
