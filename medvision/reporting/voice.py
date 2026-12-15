"""Voice-enabled report editing.

Pipeline:  audio -> local ASR (faster-whisper, optional) -> radiology-aware post-processing -> command parser -> edit operation
           -> meaning-risk check -> (confirmation if the edit could change clinical meaning) -> new draft version.

* The command parser works on text, so it can be tested and used without a microphone (typed commands use the same path).
* Anything that changes laterality, numbers/measurements, negation or anatomy needs an explicit confirmation before it is applied.
* Hindi / Gujarati code-mixing is NOT validated: recognised code-mixed words are mapped through a small lexicon and the edit is
  always routed to confirmation. This is flagged as "to be confirmed" in the requirements and is reported as such.
"""
from __future__ import annotations

import difflib
import io
import os
import re
from dataclasses import dataclass

from . import draft as D
from .nlp import (ANATOMY, FINDINGS, capitalize_sentences, meaning_signature, normalize_dictation, split_sentences)
from .templates import PLACEHOLDER

SECTION_WORDS = r"(?:clinical history|history|comparison|technique|findings?|impression|conclusion)"

CODE_MIX = {  # romanised Hindi/Gujarati words -> English (small, unvalidated lexicon)
    "baya": "left", "bayan": "left", "bayaan": "left", "daya": "right", "dayan": "right", "dayaan": "right", "dabu": "left", "jamnu": "right",
    "nahi": "no", "nahin": "no", "nathi": "no", "nahi hai": "no", "sujan": "swelling", "gaanth": "lesion", "gath": "lesion",
}
_DEVANAGARI_GUJARATI = re.compile(r"[ऀ-ॿ઀-૿]")


# ------------------------------------------------------------------------------------------ ASR
class ASRUnavailable(RuntimeError):
    pass


_ASR = None
RADIOLOGY_PROMPT = ("Radiology dictation. Brain MRI and CT report. Terms: meningioma, glioma, pituitary adenoma, haemorrhage, infarct, "
                    "midline shift, hydrocephalus, frontal lobe, temporal lobe, basal ganglia, cerebellopontine angle, left, right, "
                    "no evidence of, centimetres, millimetres.")


def transcribe(audio: bytes, language: str | None = "en") -> dict:
    """Local speech-to-text. Needs ``pip install faster-whisper`` and a model in MEDVISION_ASR_MODEL (name or folder, default 'small').
    Works fully offline once the model is on disk (set HF_HUB_OFFLINE=1)."""
    global _ASR
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ASRUnavailable("faster-whisper is not installed (pip install faster-whisper); type the command instead.") from e
    if _ASR is None:
        _ASR = WhisperModel(os.environ.get("MEDVISION_ASR_MODEL", "small"), device="cpu", compute_type="int8")
    segs, info = _ASR.transcribe(io.BytesIO(audio), language=language, initial_prompt=RADIOLOGY_PROMPT, word_timestamps=True,
                                 beam_size=5, vad_filter=True)
    words, text = [], []
    for s in segs:
        text.append(s.text.strip())
        for w in (s.words or []):
            words.append((w.word.strip(), float(w.probability)))
    return dict(text=" ".join(text).strip(), language=info.language, language_probability=float(info.language_probability), words=words)


def low_confidence_words(words: list[tuple[str, float]], thr: float = 0.6) -> list[str]:
    return [w for w, p in words if p < thr and re.search(r"[A-Za-z0-9]", w)]


_VOCAB = sorted({w for t in FINDINGS + ANATOMY for w in t.split() if len(w) >= 6})


def snap_terms(text: str, cutoff: float = 0.86) -> str:
    """Correct near-miss ASR spellings of radiology vocabulary ('menigioma' -> 'meningioma'). Conservative on purpose."""
    def fix(m):
        w = m.group(0)
        if len(w) < 6 or w.lower() in _VOCAB:
            return w
        c = difflib.get_close_matches(w.lower(), _VOCAB, n=1, cutoff=cutoff)
        return c[0] if c else w
    return re.sub(r"[A-Za-z]+", fix, text)


def postprocess_transcript(text: str) -> tuple[str, dict]:
    flags = dict(code_mixed=False, non_latin=bool(_DEVANAGARI_GUJARATI.search(text)))
    t = text
    for k in sorted(CODE_MIX, key=len, reverse=True):
        if re.search(r"\b" + re.escape(k) + r"\b", t, re.I):
            flags["code_mixed"] = True
            t = re.sub(r"\b" + re.escape(k) + r"\b", CODE_MIX[k], t, flags=re.I)
    t = snap_terms(normalize_dictation(t))
    return t, flags


# ------------------------------------------------------------------------------------------ command parsing
@dataclass
class Op:
    kind: str                    # add | replace | delete | accept | reject | undo | goto | dictate
    section: str | None = None   # section name as spoken (resolved later)
    text: str = ""
    old: str = ""
    new: str = ""
    index: int | None = None
    raw: str = ""
    code_mixed: bool = False


def _strip(s: str) -> str:
    return s.strip(" \t\n.,;:")


def parse_command(raw: str, flags: dict | None = None) -> Op:
    t = _strip(raw)
    low = t.lower()
    code_mixed = bool((flags or {}).get("code_mixed") or (flags or {}).get("non_latin"))
    mk = lambda **kw: Op(raw=raw, code_mixed=code_mixed, **kw)
    if re.fullmatch(r"(?:undo|undo that|scratch that|cancel that)", low):
        return mk(kind="undo")
    m = re.fullmatch(rf"(?:go to|move to|switch to|open)(?: the)? ({SECTION_WORDS})(?: section)?", low)
    if m:
        return mk(kind="goto", section=m.group(1))
    m = re.fullmatch(r"(accept|reject|confirm|discard)(?: all)?(?: (?:ai )?(?:finding|findings|segment|item|suggestion|impression))?(?: (?P<n>\d+|all))?", low)
    if m and (m.group(1) in ("accept", "reject", "confirm", "discard")):
        kind = "accept" if m.group(1) in ("accept", "confirm") else "reject"
        n = m.group("n")
        return mk(kind=kind, index=None if (n in (None, "all") or "all" in low.split()) else int(n),
                  text="all" if (n in (None, "all") or "all" in low.split()) else "")
    # replace / change   "replace X with Y [in the findings]"  /  "change X to Y [in the impression]"  /  "change the size from X to Y"
    m = re.fullmatch(rf"(?:replace|change|correct|amend)\s+(?:the\s+)?(?:[\w ]+?\s+)?from\s+(?P<old>.+?)\s+to\s+(?P<new>.+?)(?:\s+in(?: the)?\s+(?P<sec>{SECTION_WORDS}))?", low)
    if not m:
        m = re.fullmatch(rf"(?:replace|change|correct|amend)\s+(?P<old>.+?)\s+(?:with|to|into|by)\s+(?P<new>.+?)(?:\s+in(?: the)?\s+(?P<sec>{SECTION_WORDS}))?", low)
    if m:
        return mk(kind="replace", old=_strip(m.group("old")), new=_strip(m.group("new")), section=m.group("sec"))
    # delete
    m = re.fullmatch(rf"(?:delete|remove|strike|erase)\s+(?:the\s+)?last sentence(?:\s+(?:in|from)(?: the)?\s+(?P<sec>{SECTION_WORDS}))?", low)
    if m:
        return mk(kind="delete", text="__last_sentence__", section=m.group("sec"))
    m = re.fullmatch(rf"(?:delete|remove|strike|erase)\s+(?:the\s+)?(?:sentence (?:about|containing|with)\s+)?(?P<x>.+?)(?:\s+(?:in|from)(?: the)?\s+(?P<sec>{SECTION_WORDS}))?", low)
    if m:
        return mk(kind="delete", text=_strip(m.group("x")), section=m.group("sec"))
    # add
    m = re.fullmatch(rf"(?:in(?: the)?\s+(?P<sec>{SECTION_WORDS}),?\s+)?(?:add|insert|append|write|include)\s+(?:to(?: the)?\s+(?P<sec2>{SECTION_WORDS})[:,]?\s+)?(?P<x>.+?)(?:\s+(?:to|in|into|under)(?: the)?\s+(?P<sec3>{SECTION_WORDS}))?", low)
    if m:
        sec = m.group("sec") or m.group("sec2") or m.group("sec3")
        if not (m.group("sec3") and not m.group("x")):
            return mk(kind="add", section=sec, text=t[m.start("x"):m.end("x")])
    return mk(kind="dictate", text=t)


# ------------------------------------------------------------------------------------------ applying edits
_RISK_FIELDS = ("laterality", "numbers", "negation", "anatomy")


def risk_reasons(before: str, after: str) -> list[str]:
    a, b = meaning_signature(before), meaning_signature(after)
    out = []
    if a["laterality"] != b["laterality"]:
        out.append(f"laterality changes: {', '.join(a['laterality']) or 'none'} -> {', '.join(b['laterality']) or 'none'}")
    if a["numbers"] != b["numbers"]:
        out.append(f"numbers/measurements change: {', '.join(a['numbers']) or 'none'} -> {', '.join(b['numbers']) or 'none'}")
    if a["negation"] != b["negation"]:
        out.append("negation / presence of a finding changes: " + _neg_diff(a["negation"], b["negation"]))
    if a["anatomy"] != b["anatomy"]:
        out.append(f"anatomical location changes: {', '.join(a['anatomy']) or 'none'} -> {', '.join(b['anatomy']) or 'none'}")
    return out


def _neg_diff(a, b) -> str:
    sa, sb = {f: n for f, n in a}, {f: n for f, n in b}
    parts = []
    for f in sorted(set(sa) | set(sb)):
        if sa.get(f) != sb.get(f):
            show = lambda v: "absent" if v is None else ("negated" if v else "present")
            parts.append(f"'{f}' {show(sa.get(f))} -> {show(sb.get(f))}")
    return "; ".join(parts) or "text of negation words changed"


def _scope(draft: dict, section_name: str | None, active: str | None):
    if section_name:
        s = D.find_section_by_name(draft, section_name)
        if s is None:
            raise ValueError(f"Unknown section '{section_name}'.")
        return [s]
    return draft["sections"]


def _word_re(x: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", re.I)


def apply_op(draft: dict, op: Op, active: str | None = None, confirm: bool = False, history: list[dict] | None = None) -> dict:
    """Returns {status: applied|needs_confirmation|not_found|error, draft, changes, reasons, message}.
    ``draft`` is never mutated; a modified copy is returned. ``history`` (list of earlier drafts) is used by 'undo'."""
    res = dict(status="applied", draft=None, changes=[], reasons=[], message="", op=op.kind)
    if op.kind == "undo":
        if history:
            res.update(draft=history[-1], message="Reverted to the previous version.")
        else:
            res.update(status="error", message="Nothing to undo.")
        return res
    if op.kind == "goto":
        s = D.find_section_by_name(draft, op.section or "")
        if s is None:
            return dict(res, status="error", message=f"Unknown section '{op.section}'.")
        return dict(res, draft=draft, active_section=s["key"], message=f"Active section: {s['title']}.")
    nd = D.clone(draft)
    try:
        scope = _scope(nd, op.section, active)
    except ValueError as e:
        return dict(res, status="error", message=str(e))
    changes = []

    if op.kind in ("accept", "reject"):
        pend = [(s, g) for s in nd["sections"] for g in s["segments"] if g["status"] == "pending_review" and PLACEHOLDER not in g["text"]]
        targets = pend if op.text == "all" or op.index is None else ([pend[op.index - 1]] if 0 < op.index <= len(pend) else [])
        if not targets:
            return dict(res, status="not_found", message="No pending AI/review item with that number.")
        for s, g in targets:
            g["status"] = "accepted" if op.kind == "accept" else "rejected"
            changes.append(dict(section=s["title"], segment=g["id"], before=g["text"], after=("(accepted)" if op.kind == "accept" else "(rejected)")))
        return dict(res, draft=nd, changes=changes, message=f"{len(targets)} item(s) {'accepted' if op.kind == 'accept' else 'rejected'}.")

    if op.kind in ("add", "dictate"):
        key = (D.find_section_by_name(nd, op.section).get("key") if op.section and D.find_section_by_name(nd, op.section) else None) or active or "findings"
        sec = D.section(nd, key)
        text = capitalize_sentences(op.text.strip())
        if text and text[-1] not in ".!?":
            text += "."
        g = D.seg(text, "radiologist", "dictated" if op.kind == "dictate" else "voice command", status="accepted")
        # a dictated line that answers an open prompt replaces that placeholder (same topic words)
        for old in sec["segments"]:
            if PLACEHOLDER in old["text"] and old["text"].split(":")[0].lower().split()[0] in text.lower():
                changes.append(dict(section=sec["title"], segment=old["id"], before=old["text"], after=f"(replaced by dictation) {text}"))
                old["status"] = "rejected"
                break
        sec["segments"].append(g)
        changes.append(dict(section=sec["title"], segment=g["id"], before="", after=text))
        reasons = risk_reasons("", text)
    elif op.kind == "replace":
        pat = _word_re(op.old)
        reasons = []
        for s in scope:
            for g in s["segments"]:
                if g["status"] != "rejected" and pat.search(g["text"]):
                    before = g["text"]
                    g["text"] = pat.sub(op.new, g["text"])
                    if g["source"] == "ai_image":
                        g["source"], g["status"] = "radiologist", "accepted"  # the radiologist has edited it
                    changes.append(dict(section=s["title"], segment=g["id"], before=before, after=g["text"]))
                    reasons += risk_reasons(before, g["text"])
        if not changes:
            return dict(res, status="not_found", message=f"'{op.old}' was not found" + (f" in {op.section}." if op.section else "."))
        if len(changes) > 3:
            reasons.append(f"{len(changes)} places would change")
        reasons = list(dict.fromkeys(reasons))
    elif op.kind == "delete":
        reasons = []
        for s in scope:
            for g in s["segments"]:
                if g["status"] == "rejected":
                    continue
                sents = split_sentences(g["text"])
                if op.text == "__last_sentence__":
                    if s is not scope[-1] and op.section is None:
                        continue
                    if g is not [x for x in s["segments"] if x["status"] != "rejected"][-1]:
                        continue
                    keep = sents[:-1]
                    hit = len(sents) >= 1
                else:
                    pat = _word_re(op.text)
                    keep = [x for x in sents if not pat.search(x)]
                    hit = len(keep) != len(sents)
                if hit:
                    before = g["text"]
                    g["text"] = " ".join(keep)
                    if not g["text"]:
                        g["status"] = "rejected"
                    changes.append(dict(section=s["title"], segment=g["id"], before=before, after=g["text"] or "(segment removed)"))
                    reasons += risk_reasons(before, g["text"])
                    if op.text == "__last_sentence__":
                        break
            if op.text == "__last_sentence__" and changes:
                break
        if not changes:
            return dict(res, status="not_found", message="Nothing matching was found to delete.")
        reasons = list(dict.fromkeys(reasons))
    else:
        return dict(res, status="error", message=f"Unsupported operation '{op.kind}'.")

    if op.code_mixed:
        reasons.append("code-mixed / non-English speech was detected; this is not validated, please confirm the text")
    res.update(changes=changes, reasons=reasons)
    if reasons and not confirm:
        return dict(res, status="needs_confirmation", draft=None,
                    message="This edit could change the clinical meaning: " + "; ".join(reasons) + ". Confirm to apply.")
    return dict(res, draft=nd, message=f"{len(changes)} change(s) applied.", active_section=(op.section and D.find_section_by_name(nd, op.section) or {}).get("key"))


def handle_utterance(draft: dict, raw_text: str, active: str | None = None, confirm: bool = False, asr_low_conf: list[str] | None = None,
                     history: list[dict] | None = None) -> dict:
    """Text (or ASR transcript) -> normalised -> parsed -> applied. ASR low-confidence words always trigger confirmation."""
    text, flags = postprocess_transcript(raw_text)
    op = parse_command(text, flags)
    res = apply_op(draft, op, active=active, confirm=False if asr_low_conf else confirm, history=history)
    if asr_low_conf and res["status"] == "applied" and not confirm and op.kind not in ("undo", "goto"):
        res = apply_op(draft, op, active=active, confirm=False)
        res.update(status="needs_confirmation", draft=None,
                   reasons=res.get("reasons", []) + [f"low speech-recognition confidence on: {', '.join(asr_low_conf)}"],
                   message="Low speech-recognition confidence on: " + ", ".join(asr_low_conf) + ". Confirm to apply.")
    elif asr_low_conf and confirm and res["status"] == "applied":
        pass
    if asr_low_conf and confirm:
        res = apply_op(draft, op, active=active, confirm=True, history=history)
    res["normalized_text"], res["parsed"] = text, op
    return res
