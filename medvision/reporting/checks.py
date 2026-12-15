"""Consistency checks, critical-finding alerts and sign-off gating for a report draft.

Levels:  block  - prevents sign-off until resolved
         warn   - shown prominently, radiologist may sign with it present
         info   - FYI
Nothing here releases an unverified AI diagnosis: AI-suggested segments stay 'pending_review' (and block sign-off) until a
radiologist accepts or edits them.
"""
from __future__ import annotations

from . import draft as D
from .nlp import extract_mentions, is_critical
from .templates import PLACEHOLDER

CURRENT_SECTIONS = ("findings", "impression")
TOL = 0.10  # relative tolerance for "same" measurement


def _active_segments(draft: dict, keys=None):
    for s in draft["sections"]:
        if keys and s["key"] not in keys:
            continue
        for g in s["segments"]:
            if g["status"] != "rejected" and PLACEHOLDER not in g["text"]:
                yield s, g


def _mentions(draft: dict, keys=CURRENT_SECTIONS):
    out = []
    for s, g in _active_segments(draft, keys):
        for m in extract_mentions(g["text"]):
            out.append((s, g, m))
    return out


def _issue(level, kind, text, section=None):
    return dict(level=level, kind=kind, text=text, section=section)


def _same_lesion(a, b) -> bool:
    return a.finding == b.finding and (not a.anatomy or not b.anatomy or a.anatomy == b.anatomy)


def consistency_issues(draft: dict, hist: dict | None = None) -> list[dict]:
    ms = _mentions(draft)
    out = []
    # laterality conflicts inside the report
    for i, (s1, _, a) in enumerate(ms):
        for s2, _, b in ms[i + 1:]:
            if not _same_lesion(a, b) or a.negated != b.negated:
                continue
            if a.laterality and b.laterality and a.laterality != b.laterality and {a.laterality, b.laterality} <= {"left", "right"}:
                out.append(_issue("block", "laterality", f"Laterality conflict: '{a.finding}' is described as {a.laterality} ({s1['title']}) "
                                                         f"and {b.laterality} ({s2['title']}).", s2["title"]))
            for x in a.measurements_mm[:1]:
                for y in b.measurements_mm[:1]:
                    if abs(x - y) / max(x, y) > TOL:
                        out.append(_issue("block", "measurement", f"Measurement conflict for '{a.finding}': {x:g} mm vs {y:g} mm "
                                                                  f"({s1['title']} / {s2['title']}).", s2["title"]))
    # negation conflicts: same finding both affirmed and negated (same side/anatomy)
    for i, (s1, _, a) in enumerate(ms):
        for s2, _, b in ms[i + 1:]:
            if a.finding == b.finding and a.negated != b.negated and (not a.laterality or not b.laterality or a.laterality == b.laterality):
                out.append(_issue("block", "negation", f"Contradiction: '{a.finding}' is stated as present ({(s1 if not a.negated else s2)['title']}) "
                                                       f"and absent ({(s1 if a.negated else s2)['title']}).", s2["title"]))
    # impression finding not described in findings
    f_find = {m.finding for s, g, m in ms if s["key"] == "findings" and not m.negated}
    for s, g, m in ms:
        if s["key"] == "impression" and not m.negated and f_find and m.finding not in f_find:
            out.append(_issue("warn", "impression_unsupported", f"Impression mentions '{m.finding}' which is not described in the findings.", s["title"]))
    # vs history
    if hist:
        for pr in hist.get("prior_studies", []):
            for h in pr["findings"]:
                for s, g, m in ms:
                    if m.finding == h["finding"] and not m.negated and h.get("laterality") and m.laterality and \
                            {h["laterality"], m.laterality} == {"left", "right"}:
                        out.append(_issue("warn", "laterality_vs_history", f"'{m.finding}' is {m.laterality} in this report but {h['laterality']} in the "
                                                                           f"prior report ({pr['source']}): confirm side.", s["title"]))
    # dedupe
    seen, uniq = set(), []
    for i in out:
        k = (i["kind"], i["text"])
        if k not in seen:
            seen.add(k)
            uniq.append(i)
    return uniq


def critical_alerts(draft: dict) -> list[dict]:
    out = []
    for s, g, m in _mentions(draft):
        if not m.negated and is_critical(m.finding):
            verified = g["source"] != "ai_image" or g["status"] == "accepted"
            out.append(dict(level="critical" if verified else "potentially_critical",
                            text=f"{'Critical finding in report' if verified else 'UNVERIFIED AI-suggested critical finding'}: "
                                 f"{m.laterality + ' ' if m.laterality else ''}{m.finding} ({s['title']}). "
                                 + ("Communicate to the referring clinician per department policy and document the communication."
                                    if verified else "Review the images; do not communicate until confirmed."), section=s["title"]))
    return out + [a for a in draft.get("alerts", []) if a["level"] in ("potentially_critical", "history_critical")]


def run_checks(draft: dict, hist: dict | None = None) -> dict:
    issues = consistency_issues(draft, hist)
    for p in D.open_placeholders(draft):
        issues.append(_issue("block", "placeholder", f"Unresolved placeholder in {p['section']}: {p['text']}", p["section"]))
    for p in D.pending_reviews(draft):
        issues.append(_issue("block", "pending_ai", f"Not yet reviewed ({p['section']}): {p['text'][:90]}...", p["section"]))
    alerts = critical_alerts(draft)
    for x in draft.get("excluded_history", []):
        issues.append(_issue("warn", "history_excluded", f"History document excluded (wrong patient?): {x['source']}: {x['note']}"))
    return dict(issues=issues, alerts=alerts, blocking=[i for i in issues if i["level"] == "block"], n_block=sum(i["level"] == "block" for i in issues),
                n_warn=sum(i["level"] == "warn" for i in issues))


def signoff_blockers(draft: dict, radiologist: str | None, images_reviewed: bool, hist: dict | None = None) -> list[str]:
    r = run_checks(draft, hist)
    b = [i["text"] for i in r["blocking"]]
    if not (radiologist or "").strip():
        b.insert(0, "Radiologist name is required to sign off.")
    if not images_reviewed:
        b.insert(0, "Confirm that you have reviewed the images yourself.")
    return b
