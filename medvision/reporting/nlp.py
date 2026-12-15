"""Rule-based radiology language utilities (runs fully offline, deterministic, no external services).

* sentence splitting, laterality / anatomy / finding vocabulary
* NegEx-style negation detection with a scope window
* measurement parsing (mm / cm, "2.3 x 1.8 cm")
* spoken-to-written normalisation for dictation ("two point three centimetres" -> "2.3 cm")

The vocabulary is intentionally small and explicit so that every decision can be audited; it is NOT a replacement for a
validated clinical NLP model and is meant to be extended per department (see ``medvision/reporting/templates.py``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LATERALITY = {
    "left": "left", "lt": "left", "l": None, "right": "right", "rt": "right", "bilateral": "bilateral",
    "bilaterally": "bilateral", "both": "bilateral", "midline": "midline", "central": "midline",
}
OPPOSITE = {"left": "right", "right": "left"}

ANATOMY = [
    "frontal lobe", "parietal lobe", "temporal lobe", "occipital lobe", "frontal", "parietal", "temporal", "occipital",
    "basal ganglia", "thalamus", "caudate", "putamen", "internal capsule", "corpus callosum", "cerebellum", "cerebellar",
    "brainstem", "pons", "medulla", "midbrain", "lateral ventricle", "third ventricle", "fourth ventricle", "ventricles",
    "ventricular system", "sella", "pituitary", "cerebellopontine angle", "cpa angle", "sylvian fissure", "falx",
    "tentorium", "extra-axial", "subdural", "epidural", "subarachnoid", "orbit", "paranasal sinuses", "mastoid",
    "skull", "calvarium", "skull base", "white matter", "grey matter", "gray matter", "insula", "hippocampus",
    "cavernous sinus", "internal carotid", "middle cerebral artery", "mca", "posterior fossa", "convexity",
]
FINDINGS = [
    "infarct", "infarction", "haemorrhage", "hemorrhage", "hematoma", "haematoma", "mass lesion", "mass effect", "mass",
    "lesion", "tumour", "tumor", "meningioma", "glioma", "metastasis", "metastases", "oedema", "edema", "hydrocephalus",
    "midline shift", "herniation", "aneurysm", "fracture", "atrophy", "enhancement", "abscess", "calcification",
    "cyst", "sol", "space occupying lesion", "hyperintensity", "hypointensity", "hypodensity", "hyperdensity",
    "restricted diffusion", "thrombosis", "stenosis", "contusion", "pneumocephalus", "effusion", "gliosis", "ischaemia",
    "ischemia", "adenoma", "schwannoma", "craniotomy", "shunt",
]
CRITICAL_TERMS = [
    "haemorrhage", "hemorrhage", "hematoma", "haematoma", "midline shift", "herniation", "hydrocephalus", "mass effect",
    "abscess", "acute infarct", "aneurysm", "contusion", "pneumocephalus", "restricted diffusion",
]
NEGATION_CUES = [
    r"no evidence of", r"negative for", r"absence of", r"free of", r"rule[sd]? out", r"ruled out", r"without", r"no signs? of",
    r"not seen", r"not identified", r"not demonstrated", r"not (?:evident|present|visualised|visualized)", r"no", r"nil",
    r"unremarkable", r"denies", r"resolved",
]
_NEG_RE = re.compile(r"\b(" + "|".join(NEGATION_CUES) + r")\b", re.I)
_BREAKERS = re.compile(r"\b(but|however|although|except|apart from|though)\b|[;:]", re.I)

NUM = r"\d+(?:\.\d+)?"
MEAS_RE = re.compile(rf"(?P<a>{NUM})\s*(?:(?P<ua>mm|cm)\s*)?(?:(?:x|×|by)\s*(?P<b>{NUM})\s*(?:(?P<ub>mm|cm)\s*)?)?(?:(?:x|×|by)\s*(?P<c>{NUM})\s*)?(?P<u>mm|cm)\b", re.I)


@dataclass
class Mention:
    finding: str
    anatomy: str | None
    laterality: str | None
    negated: bool
    measurements_mm: list[float] = field(default_factory=list)
    sentence: str = ""
    start: int = 0

    def key(self) -> tuple:
        return (self.finding, self.anatomy)

    def as_dict(self) -> dict:
        return dict(finding=self.finding, anatomy=self.anatomy, laterality=self.laterality, negated=self.negated,
                    measurements_mm=self.measurements_mm, sentence=self.sentence)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    # do not split on decimal points or common abbreviations
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", text)
    return [p.strip() for p in parts if p.strip()]


def parse_measurements(text: str) -> list[float]:
    """All dimensions in mm found in text ('2.3 x 1.8 cm' -> [23, 18])."""
    out: list[float] = []
    for m in MEAS_RE.finditer(text):
        u = (m.group("u") or "mm").lower()
        for g in ("a", "b", "c"):
            v = m.group(g)
            if v is not None:
                out.append(round(float(v) * (10 if u == "cm" else 1), 1))
    return out


def _laterality_near(sentence: str, pos: int) -> str | None:
    window = sentence[max(0, pos - 45): pos + 25].lower()
    found = []
    for m in re.finditer(r"\b(left|right|bilateral(?:ly)?|midline|lt|rt)\b", window):
        found.append((abs(m.start() - (pos - max(0, pos - 45))), LATERALITY.get(m.group(1), None)))
    found = [f for f in found if f[1]]
    return min(found)[1] if found else None


def _anatomy_near(sentence: str, pos: int) -> str | None:
    """Anatomy for the finding at ``pos``: nearest term in the same clause, preferring terms that precede the finding."""
    low = sentence.lower()
    bounds = [0] + [m.end() for m in _BREAKERS.finditer(low)] + [len(low)]
    lo = max(b for b in bounds if b <= pos)
    hi = min(b for b in bounds if b > pos)
    best = None
    for a in sorted(ANATOMY, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(a) + r"\b", low):
            if not (lo <= m.start() < hi):
                continue
            d = (pos - m.end()) if m.end() <= pos else (m.start() - pos + 40)  # terms before the finding win
            if best is None or d < best[0]:
                best = (d, a)
    return best[1] if best else None


def is_negated(sentence: str, pos: int) -> bool:
    """NegEx-style: a negation cue shortly before the term, with no scope breaker in between."""
    before = sentence[max(0, pos - 60): pos]
    brk = list(_BREAKERS.finditer(before))
    if brk:
        before = before[brk[-1].end():]
    cues = list(_NEG_RE.finditer(before))
    if not cues:
        return False
    tail = before[cues[-1].end():]
    return len(tail.split()) <= 7


def extract_mentions(text: str) -> list[Mention]:
    mentions: list[Mention] = []
    for s in split_sentences(text):
        low = s.lower()
        taken: list[tuple[int, int]] = []
        for f in sorted(FINDINGS, key=len, reverse=True):
            for m in re.finditer(r"\b" + re.escape(f) + r"\b", low):
                if any(a <= m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                meas = parse_measurements(s)
                mentions.append(Mention(finding=_canon_finding(f), anatomy=_anatomy_near(s, m.start()),
                                        laterality=_laterality_near(s, m.start()), negated=is_negated(s, m.start()),
                                        measurements_mm=meas, sentence=s, start=m.start()))
    return mentions


_CANON = {"hemorrhage": "haemorrhage", "haematoma": "hematoma", "tumor": "tumour", "edema": "oedema", "gray matter": "grey matter",
          "ischemia": "ischaemia", "infarction": "infarct", "metastases": "metastasis", "sol": "space occupying lesion",
          "mass lesion": "mass"}


def _canon_finding(f: str) -> str:
    return _CANON.get(f, f)


def is_critical(finding: str) -> bool:
    return any(c in finding or finding in c for c in CRITICAL_TERMS)


# ------------------------------------------------------------------------------------------ dictation normalisation
_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMWORD = r"(?:" + "|".join(sorted(list(_UNITS) + list(_TENS) + ["hundred"], key=len, reverse=True)) + r")"
_NUMSEQ_RE = re.compile(rf"\b{_NUMWORD}(?:[\s-]+(?:and\s+)?{_NUMWORD})*\b", re.I)


def _words_to_int(words: list[str]) -> int | None:
    total, cur, seen = 0, 0, False
    for w in words:
        w = w.lower()
        if w == "and":
            continue
        if w in _UNITS:
            cur += _UNITS[w]; seen = True
        elif w in _TENS:
            cur += _TENS[w]; seen = True
        elif w == "hundred":
            cur = max(cur, 1) * 100; seen = True
        else:
            return None
    return total + cur if seen else None


def _replace_number_words(text: str) -> str:
    def digits_after_point(m):
        return m.group(0)

    # "two point three" / "point five" / "zero point five"
    def conv(m):
        seq = re.split(r"[\s-]+", m.group(0).strip())
        if "point" in [s.lower() for s in seq]:
            return m.group(0)
        n = _words_to_int(seq)
        return str(n) if n is not None else m.group(0)

    # decimals first
    dec = re.compile(rf"\b((?:{_NUMWORD}[\s-]*)+)\s+(?:point|dot)\s+((?:{_NUMWORD}[\s-]*)+)\b", re.I)

    def conv_dec(m):
        a = _words_to_int(re.split(r"[\s-]+", m.group(1).strip()))
        frac = "".join(str(_UNITS[w.lower()]) for w in re.split(r"[\s-]+", m.group(2).strip()) if w.lower() in _UNITS)
        trail = m.group(0)[len(m.group(0).rstrip()):]
        if a is None or not frac:
            return m.group(0)
        return f"{a}.{frac}{trail}"
    text = dec.sub(conv_dec, text)
    text = re.sub(rf"\b(?:point|dot)\s+((?:{_NUMWORD}[\s-]*)+)\b", lambda m: "0." + "".join(str(_UNITS[w.lower()]) for w in re.split(r"[\s-]+", m.group(1).strip()) if w.lower() in _UNITS) + m.group(0)[len(m.group(0).rstrip()):], text, flags=re.I)
    return _NUMSEQ_RE.sub(conv, text)


def normalize_dictation(text: str) -> str:
    """Spoken-form -> written-form for radiology dictation (numbers, units, punctuation, laterality abbreviations)."""
    t = " " + text.strip() + " "
    t = re.sub(r"\b(centi\s*met(?:er|re)s?|centimet(?:er|re)s?)\b", "cm", t, flags=re.I)
    t = re.sub(r"\b(milli\s*met(?:er|re)s?|millimet(?:er|re)s?)\b", "mm", t, flags=re.I)
    t = re.sub(r"\bc\s*m\b", "cm", t, flags=re.I)
    t = _replace_number_words(t)
    t = re.sub(r"(\d)\s+point\s+(\d)", r"\1.\2", t, flags=re.I)
    t = re.sub(rf"({NUM})\s*(?:by|times|cross)\s*({NUM})", r"\1 x \2", t, flags=re.I)
    t = re.sub(r"\b(?:full stop|period)\b", ".", t, flags=re.I)
    t = re.sub(r"\bcomma\b", ",", t, flags=re.I)
    t = re.sub(r"\b(?:new line|next line)\b", "\n", t, flags=re.I)
    t = re.sub(r"\b(lt|left sided)\b", "left", t, flags=re.I)
    t = re.sub(r"\b(rt|right sided)\b", "right", t, flags=re.I)
    t = re.sub(r"\bhaem", "haem", t, flags=re.I)
    t = re.sub(r"\s+([.,])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def capitalize_sentences(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def meaning_signature(text: str) -> dict:
    """Clinically meaningful features of a text, used to detect edits that could change its meaning."""
    ms = extract_mentions(text)
    return dict(
        laterality=sorted({m.laterality for m in ms if m.laterality}) or sorted(set(re.findall(r"\b(left|right|bilateral)\b", text.lower()))),
        numbers=sorted(re.findall(NUM, text)),
        negation=sorted((m.finding, m.negated) for m in ms),
        anatomy=sorted({m.anatomy for m in ms if m.anatomy}),
        findings=sorted({m.finding for m in ms if not m.negated}),
    )
