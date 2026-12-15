# AI-assisted brain CT/MRI reporting (MedVision AI "Reporting" workflow)

Implements the use case *AI-Assisted Brain CT/MRI Reporting with Clinical History Integration and Voice-Enabled Editing* as a research prototype inside MedVision AI.
Everything runs **on-premise** (local models, local SQLite, local files). No request leaves the machine.

> **Status: research prototype, not a medical device and not clinically validated.** The radiologist reviews every image and signs every report.
> All numbers below come from a **synthetic** benchmark and show that the mechanics work; they say nothing about clinical accuracy.

## Workflow

1. **Ingest DICOM** (`.dcm` files or a zip; one study). Parsed with pydicom: series grouped by SeriesInstanceUID, CT HU brain window (40/80) or MR percentile windowing, MONOCHROME1 handled, non-DICOM/non CT-MR files skipped, multi-study uploads rejected, patient name masked.
2. **Ingest history** (txt / pdf / docx): referral, prior radiology report, discharge summary, notes. Each item keeps source file and date; dates in ISO, Indian `dd/mm/yyyy` and written forms; multi-dated note files are split. Documents stating a different patient id are **excluded and flagged** (wrong-patient protection). Documents with no patient id are linked by upload only, with a note asking to confirm.
3. **Image analysis** (MRI only): the trained brain-tumour-type classifiers (DenseNet121, EfficientNetB0, BiomedCLIP probe), soft-voted over nine slices with OOD detection. Output is always *"AI-suggested, unverified"* with agreement/slice-support and warnings (non-T1 series, OOD, disagreement).
   **CT:** no validated CT image model exists in this build. CT studies get `supported = false`, the findings stay open for the radiologist, nothing is invented.
4. **Draft** from a department template (`data/report_templates/*.json`, schema in `medvision/reporting/templates.py`; built-in brain MRI and CT templates). Sections: clinical history, comparison, technique, findings, impression. Every segment carries provenance (AI image / history + file + date / template / radiologist) and status (pending review / accepted / rejected). Current-scan findings and history are kept in separate sections. Un-assessed items are left as `[to be completed by radiologist]`; **normal findings are never pre-filled**.
5. **Edit by voice or typed command.** Audio -> local ASR (optional `faster-whisper`, offline once the model is on disk) -> radiology-aware post-processing ("two point three by one point eight centimetres" -> "2.3 x 1.8 cm", `lt` -> left, near-miss term snapping) -> command parser (`add to findings ...`, `replace X with Y in the impression`, `delete last sentence`, `accept all`, `undo`, `go to technique`, plain dictation) -> edit operation.
   **Meaning-change guard:** if an edit changes laterality, numbers/measurements, negation (presence/absence) or anatomical location, or the ASR had low-confidence words, or code-mixed speech was detected, it is *not applied* until the radiologist confirms (UI shows the before/after). Original drafts are never mutated; every applied edit is a new version.
6. **Consistency checks and alerts:** laterality conflicts (within report and versus prior reports), conflicting measurements (>10 %), present/absent contradictions, impression findings absent from the findings, unresolved placeholders, unreviewed AI segments. Critical-finding lexicon (haemorrhage, midline shift, herniation, ...) raises an alert; an AI-suggested critical finding is shown as *potentially critical, unverified* and is never released as a diagnosis.
7. **Sign-off gating:** needs radiologist name, an explicit "I reviewed the images" confirmation and zero blocking issues. Signed reports are locked.
8. **Optional plain-language summary** for the patient, built from the *signed* report with fixed glossary templates (no generative model, so nothing can be invented) and clearly labelled as not replacing the report.
9. **Audit log** of draft generation, edits (raw and normalised text, confirmed or not), refused sign-offs, sign-off and summary generation. Versioned drafts are stored in SQLite.

Interfaces: Streamlit page **Reporting**, REST `/reporting/*` (see `medvision/api/reporting_routes.py`; OpenAPI at `/docs`), Python `medvision.reporting.service`.

## Synthetic benchmark (`python scripts/eval_reporting.py`, raw output in `runs/research/reporting_eval.json`)

| Check | MRI | CT |
|---|---|---|
| End-to-end draft time, models warm (load DICOM -> analyse -> history -> draft), CPU | median 5.4 s, max 5.9 s (n = 6), all < 10 s | 0.01 s (no image model) |
| First call after start-up (model loading) | 15 s (over the 10 s target) | 0.02 s |
| Image analysis available | yes (tumour-type only) | **no** |
| Risky edits flagged for confirmation (laterality, numbers, anatomy, negation; 8 commands each) | 8/8 | 8/8 |
| Harmless edits applied without confirmation | 4/5 (the miss, a finding-word swap, is conservatively flagged) | 4/5 |

Modality-independent (generated text): history finding/negation precision and recall 1.00 on 60 documents, date accuracy 1.00, measurement accuracy 1.00, wrong-patient exclusion 1.00; consistency-check detection 30/30 for laterality, measurement and negation conflicts with 0 false positives on clean drafts; dictation normalisation 7/7.

**How to read these numbers.** The test documents and commands are generated from the same vocabulary and sentence patterns the rule-based NLP was written for, so near-perfect scores are expected and are **not evidence that it handles real reports**. Real hospital text (abbreviations, typos, free-form grammar, scanned PDFs, Hindi/Gujarati/English code-mixing) will be harder. The MRI timing is on synthetic DICOMs built from public images that the models were probably trained on, so the model's "100 %" confidence in the demo is not a measure of accuracy either (see `docs/RESULTS.md` for real held-out results and the poor external generalisation of the brain MRI classifiers).

## Known limitations

* No validated CT model; MRI classifiers recognise tumour *types* on mostly T1-contrast slices only. They cannot read infarct, haemorrhage, demyelination, etc. A normal AI result does not mean a normal scan.
* Clinical NLP is rule-based (NegEx-style); an on-premise LLM could replace `history.extract_items` behind the same data model but would need its own validation.
* Voice: ASR is optional and needs a local model (`pip install faster-whisper`; set `MEDVISION_ASR_MODEL` to a downloaded model folder, `HF_HUB_OFFLINE=1`). Without it, typed commands use the identical path. **Hindi/Gujarati code-mixing is not validated** ("to be confirmed" in the requirements): a small romanised lexicon is mapped and such edits always require confirmation.
* BiomedCLIP weights are a one-time download from Hugging Face; after caching the system is offline.
* Not integrated with PACS/RIS/EMR; DICOM is uploaded. No authentication or role model beyond the typed radiologist name (a real deployment needs hospital SSO, TLS and access control).
* Required next step for any real use: validation by radiologists on de-identified hospital studies and reports, measuring time saved, edit distance, missed/incorrect findings and error categories per modality.
