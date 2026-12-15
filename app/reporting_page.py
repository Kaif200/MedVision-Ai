"""Streamlit 'Reporting' page: AI-assisted brain CT/MRI reporting with history integration and voice-enabled editing.
Talks to the API (/reporting/*). Decision-support research prototype: the radiologist stays responsible for the report."""
from __future__ import annotations

import streamlit as st

SRC_BADGE = {"ai_image": "AI-suggested", "history": "From history", "template": "Template", "radiologist": "Radiologist"}


def _state(api, cid):
    r, err = api("GET", f"/reporting/cases/{cid}")
    if r is None:
        st.error(err)
        return None
    return r.json()


def render(api, page_header, chip):
    page_header("Reporting", "Brain CT / MRI draft reports with clinical-history integration and voice-enabled editing")
    st.markdown(
        "<div class='note'>Runs entirely on this machine (no external cloud). Every AI-suggested item is marked <b>unverified</b> and blocks sign-off "
        "until you accept or edit it. Demo studies are <b>synthetic</b>; no validated CT image model exists in this build.</div>", unsafe_allow_html=True)

    ss = st.session_state
    ss.setdefault("rcase", None)
    ss.setdefault("rpending", None)
    ss.setdefault("rmsg", None)

    with st.expander("Open or create a case", expanded=ss.rcase is None):
        t1, t2, t3 = st.tabs(["Upload DICOM", "Demo studies", "Existing cases"])
        with t1:
            dcm = st.file_uploader("DICOM files (one study; .dcm files or a .zip)", accept_multiple_files=True, key="r_dcm")
            hist = st.file_uploader("Patient history (prior reports, referral, notes, discharge summaries: txt / pdf / docx)", accept_multiple_files=True, key="r_hist")
            tpls, _ = api("GET", "/reporting/templates")
            names = [k for k in (tpls.json() if tpls is not None else {}) if not k.startswith("INVALID")]
            tpl = st.selectbox("Template", ["(auto by modality)"] + names)
            if st.button("Generate draft", type="primary", disabled=not dcm):
                files = [("dicom", (f.name, f.getvalue())) for f in dcm] + [("history", (f.name, f.getvalue())) for f in hist]
                with st.spinner("Analysing images and building the draft..."):
                    r, err = api("POST", "/reporting/cases", files=files, data={} if tpl.startswith("(") else {"template": tpl}, timeout=600)
                if r is None:
                    st.error(err)
                else:
                    ss.rcase, ss.rpending = r.json()["id"], None
                    st.rerun()
        with t2:
            st.caption("Synthetic data built from public brain-tumour preview images (MR) and a noise placeholder (CT). Demo history includes a wrong-patient note that must be excluded.")
            c = st.columns(2)
            for col, kind, lab in ((c[0], "mr", "Demo MRI brain + history"), (c[1], "ct", "Demo CT brain + history")):
                if col.button(lab, key=f"demo_{kind}"):
                    from medvision.reporting import demo
                    d = demo.demo_mr() if kind == "mr" else demo.demo_ct()
                    files = [("dicom", (n, b)) for n, b in d] + [("history", (n, t.encode())) for n, t in demo.demo_history()]
                    with st.spinner("Analysing..."):
                        r, err = api("POST", "/reporting/cases", files=files, timeout=600)
                    if r is None:
                        st.error(err)
                    else:
                        ss.rcase, ss.rpending = r.json()["id"], None
                        st.rerun()
        with t3:
            r, _ = api("GET", "/reporting/cases")
            rows = r.json() if r is not None else []
            if rows:
                opt = {f"{x['created_at']} | {x['patient_id']} | {x['modality']} | {x['status']} | {x['id']}": x["id"] for x in rows}
                pick = st.selectbox("Case", list(opt))
                if st.button("Open"):
                    ss.rcase, ss.rpending = opt[pick], None
                    st.rerun()
            else:
                st.info("No cases yet.")

    cid = ss.rcase
    if not cid:
        return
    s = _state(api, cid)
    if s is None:
        return
    h, chk, draft = s["header"], s["checks"], s["draft"]
    signed = s["status"] == "signed"

    m = st.columns(5)
    m[0].metric("Patient", f"{h['patient_id']}")
    m[1].metric("Study", f"{h['modality']} {h['study_date']}")
    tm = s["timing"] or {}
    m[2].metric("Draft time", f"{tm.get('total_s', 0):.1f} s", help="Target < 10 s with models loaded; the first run after start-up includes model loading.")
    m[3].metric("Blocking items", chk["n_block"])
    m[4].metric("Status", "SIGNED" if signed else f"Draft v{s['version']}")

    for a in chk["alerts"]:
        (st.error if a["level"] in ("critical", "history_critical") else st.warning)(f"**{a['level'].replace('_', ' ').upper()}**: {a['text']}")
    for w in s["analysis"].get("warnings", []):
        st.warning(w)

    left, right = st.columns([1, 2])
    with left:
        n = 1
        r, _ = api("GET", f"/reporting/cases/{cid}/slice.png")
        st.caption("Image preview (central slice)")
        if r is not None:
            st.image(r.content, use_container_width=True)
        an = s["analysis"]
        if an.get("supported"):
            st.caption("AI probabilities (mean over sampled slices and models)")
            st.bar_chart(an["probabilities"])
            st.caption(f"Models: {', '.join(an['models_used'])} | agreement {an['model_agreement']:.0%} | OOD slices {an['ood_fraction']:.0%}")
        else:
            st.info("No automated image analysis for this modality; findings are entered by the radiologist.")
        if s["history"]:
            st.caption("History documents")
            for x in s["history"]:
                st.markdown(f"{'✅' if x['linked'] else '⛔'} `{x['source']}` · {x['doc_type']} · {x['date'] or 'no date'}" + (f"  \n<small>{x['link_note']}</small>" if x["link_note"] else ""),
                            unsafe_allow_html=True)

    with right:
        st.subheader("Draft report")
        sections = {sec["title"]: sec["key"] for sec in draft["sections"]}
        active_title = st.radio("Active section (dictation target)", list(sections), horizontal=True, index=list(sections.values()).index("findings") if "findings" in sections.values() else 0)
        active = sections[active_title]
        for sec in draft["sections"]:
            st.markdown(f"**{sec['title']}**")
            for g in sec["segments"]:
                if g["status"] == "rejected":
                    continue
                open_ph = "[to be completed" in g["text"]
                tag = "OPEN" if open_ph else ("UNVERIFIED" if g["status"] == "pending_review" and g["source"] == "ai_image" else SRC_BADGE.get(g["source"], g["source"]))
                kind = "warn" if open_ph else ("warn" if g["status"] == "pending_review" else "")
                ref = f" <small>({g['ref']})</small>" if g.get("ref") and g["source"] == "history" else ""
                st.markdown(f"{chip(tag, kind)} {g['text']}{ref}", unsafe_allow_html=True)

        if not signed:
            st.markdown("---")
            st.subheader("Edit by voice or typed command")
            st.caption("Examples: *add to findings 2 point 3 by 1 point 8 centimetres right frontal extra-axial mass* · *replace right with left in the findings* · "
                       "*delete last sentence* · *accept all* · *undo*. Edits that change laterality, numbers, negation or anatomy ask for confirmation.")
            audio = None
            if hasattr(st, "audio_input"):
                audio = st.audio_input("Record a command (needs a local ASR model, otherwise type below)", key=f"aud_{cid}")
            with st.form("cmd", clear_on_submit=True):
                txt = st.text_input("Command / dictation")
                go = st.form_submit_button("Apply")
            if audio is not None and st.button("Transcribe and apply recording"):
                r, err = api("POST", f"/reporting/cases/{cid}/voice", files={"audio": ("rec.wav", audio.getvalue())}, data={"active_section": active}, timeout=300)
                if r is None:
                    st.error(f"{err}")
                else:
                    j = r.json()
                    st.caption(f"Heard: “{j.get('transcript', '')}”")
                    if j["status"] == "needs_confirmation":
                        ss.rpending = dict(text=j["transcript"], reasons=j["reasons"], changes=j["changes"])
                    else:
                        ss.rmsg = j["message"]
                    st.rerun()
            if go and txt.strip():
                r, err = api("POST", f"/reporting/cases/{cid}/edit", data={"text": txt, "active_section": active})
                if r is None:
                    st.error(err)
                else:
                    j = r.json()
                    if j["status"] == "needs_confirmation":
                        ss.rpending = dict(text=txt, reasons=j["reasons"], changes=j["changes"])
                    else:
                        ss.rmsg = f"{j['status']}: {j['message']}"
                        ss.rpending = None
                    st.rerun()
            if ss.rmsg:
                st.info(ss.rmsg)
                ss.rmsg = None
            if ss.rpending:
                p = ss.rpending
                st.warning("**Confirmation needed** (this edit could change the clinical meaning)")
                for x in p["reasons"]:
                    st.markdown(f"- {x}")
                for ch in p["changes"]:
                    st.markdown(f"<small>{ch['section']}</small>  \n~~{ch['before'] or '(new text)'}~~ → **{ch['after']}**", unsafe_allow_html=True)
                c = st.columns(2)
                if c[0].button("Confirm and apply", type="primary"):
                    r, err = api("POST", f"/reporting/cases/{cid}/edit", data={"text": p["text"], "active_section": active, "confirm": "true"})
                    ss.rmsg = (r.json()["message"] if r is not None else err)
                    ss.rpending = None
                    st.rerun()
                if c[1].button("Cancel"):
                    ss.rpending = None
                    st.rerun()

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Checks")
        if not chk["issues"]:
            st.success("No issues found.")
        for i in chk["issues"]:
            icon = {"block": "⛔", "warn": "⚠️", "info": "ℹ️"}[i["level"]]
            st.markdown(f"{icon} **{i['kind'].replace('_', ' ')}**: {i['text']}")
    with c2:
        st.subheader("Sign-off")
        if signed:
            so = s["signoff"]
            st.success(f"Signed by {so['radiologist']} at {so['at']} (draft v{so['version']}).")
        else:
            name = st.text_input("Radiologist name", key="r_name")
            ok = st.checkbox("I have reviewed the images myself and take responsibility for this report", key="r_ok")
            if st.button("Sign off", type="primary"):
                r, err = api("POST", f"/reporting/cases/{cid}/signoff", data={"radiologist": name, "images_reviewed": "true" if ok else "false"})
                if r is None:
                    st.error("Cannot sign off yet. See the checks list" if "[" not in str(err) else "Cannot sign off:\n\n" + "\n".join("- " + b for b in __import__("json").loads(err)))
                else:
                    st.rerun()
        rt, _ = api("GET", f"/reporting/cases/{cid}/report.txt")
        if rt is not None:
            st.download_button("Download report text", rt.text, file_name=f"report_{cid}.txt")
        if signed and st.button("Plain-language patient summary"):
            r, err = api("GET", f"/reporting/cases/{cid}/patient-summary")
            st.info(r.json()["summary"] or "No recognised findings to summarise.") if r is not None else st.error(err)
    with st.expander("Audit log and versions"):
        r, _ = api("GET", f"/reporting/cases/{cid}/audit")
        if r is not None:
            st.dataframe([{"time": a["ts"], "actor": a["actor"], "action": a["action"], "detail": str(a["detail"])[:160]} for a in r.json()], use_container_width=True)
