# MedVision AI

*Design and Developed by Kaifi.*

Medical image classification with deep learning, transfer learning and explainable AI - an end-to-end,
**research prototype** (training → evaluation → inference → XAI → API → dashboard → PDF reports → Docker).

> **Not a medical device.** MedVision AI has not been clinically validated and must not be used for diagnosis or
> treatment. Heatmaps are *model explanations* (what influenced the network), **not** confirmed disease locations.

## What is inside

| Area | Implementation |
|---|---|
| Datasets | Chest X-ray (pneumonia) · Skin lesion (benign/malignant, HAM10000/ISIC) · Retinal DR · Brain MRI (4 classes, Kaggle). MedMNIST datasets download automatically; brain MRI is fetched from Kaggle via `kagglehub`. NIH ChestX-ray14 (via ChestMNIST) is used for external validation. |
| Models | Custom CNN (conv/BN/ReLU/max-pool/dropout/FC/softmax), ResNet50, EfficientNet-B0, DenseNet121, MobileNetV2, ViT-Tiny (timm, ImageNet-pretrained). Identical splits for all. |
| Preprocessing | resize, NL-means denoising, CLAHE, ImageNet normalisation, Albumentations with **per-modality** augmentation policy (e.g. no flips for chest X-ray), class-imbalance handling (weighted loss / sampler), duplicate-image removal across splits, group (patient-level) splitting when ids exist. |
| XAI | Grad-CAM and Grad-CAM++ (own implementation, CNNs + ViT), SHAP (GradientExplainer), LIME; overlays, side-by-side views, faithfulness / consistency metrics. |
| Evaluation | accuracy, precision, recall, F1, sensitivity, specificity, ROC-AUC, PR-AUC, confusion matrix, ROC/PR curves, 95 % bootstrap CIs, ECE/Brier/reliability, temperature scaling, subgroup analysis helper. |
| Safety features | upload validation, MC-dropout uncertainty, entropy/epistemic warnings, low-confidence warning, Mahalanobis OOD detection, modality sanity check. |
| Research | ensembles, robustness (5 corruptions × 3 levels), FGSM/PGD, external validation, explainability consistency, FedAvg simulation (non-IID), SimCLR self-supervised pre-training, ViT. |
| App | FastAPI backend + SQLite/PostgreSQL history + Streamlit dashboard + PDF reports + training from the UI. |

## Quick start

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt            # CPU torch is fine; GPU torch is picked up automatically
python scripts/download_data.py --task all --size 64
python scripts/train_all.py --tasks retina_dr --epochs 8          # all 6 models on one task
python scripts/run_research.py --task retina_dr                   # ensemble / robustness / OOD / XAI consistency
uvicorn medvision.api.main:app --port 8000                        # backend  (docs at /docs)
streamlit run app/streamlit_app.py                                # dashboard (set MEDVISION_API if remote)
```

Checkpoints land in `runs/<task>/<model>/` (`best.pt`, `metrics.json`, `history.json`, `test_predictions.npz`).
The `runs/` folder in this repository contains the checkpoints trained for the report in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) (64×64 inputs, short CPU schedules).

Run the tests (no downloads needed; they use a tiny synthetic task):

```powershell
python -m pytest tests -q
```

### Deploy to a Hugging Face Space

```powershell
$env:HF_TOKEN = "hf_xxx"          # a *write* token from huggingface.co/settings/tokens
python scripts/deploy_hf.py --repo <your-username>/medvision-ai --private   # drop --private for a public demo; --dry-run only stages the files
```

The script stages code + trained checkpoints (~1.2 GB, no raw datasets), uses `Dockerfile.hf` as the Space's Dockerfile and uploads it; the first build takes roughly 10-15 minutes. The Space uses CPU only, so the BiomedCLIP probes and test-time augmentation are slower there. Anyone with a public link can upload images, so keep the Space private unless you really want a public demo.

### Docker

```powershell
docker compose up --build        # API :8000, UI :8501; ./runs and ./data are mounted
```
`Dockerfile.hf` runs API + UI in one container for Hugging Face Spaces (Docker SDK, port 7860); `render.yaml` is a Render blueprint.
Upload your `runs/` checkpoints (or train inside the container) - the app only offers tasks with trained models.
No authentication is built in: put the API behind an authenticating proxy before exposing it, and do not upload real patient data to an unsecured deployment.

## API (excerpt)

`POST /predict` (file, task, model, mc_samples) · `GET /explain/{id}?methods=gradcam,gradcampp,shap,lime` ·
`POST /compare` · `GET /history` · `POST /history/{id}/feedback` · `GET /report/{id}.pdf` · `GET /stats` ·
`GET /metrics/{task}` · `POST /train` · `GET /train/status`. Interactive docs at `http://localhost:8000/docs`.

## Layout

```
medvision/   config, data, preprocess, models, train, metrics, uncertainty, inference, db, reports, plots
  xai/       gradcam.py (Grad-CAM/++), explain.py (SHAP, LIME)
  research/  robustness, consistency, federated, ssl, ensemble
  api/       FastAPI app
app/         Streamlit UI          scripts/   download, train, research, notebook generator
notebooks/   evaluation.ipynb      tests/     pytest suite              docs/METHODOLOGY.md
```

## Honest limitations

* **Resolution / compute.** Default models use 64×64 inputs and few epochs so everything trains on a CPU. Published-level accuracy needs 224 px, longer schedules and a GPU (`--size 224` after `download_data.py --size 224`; ImageNet backbones then work at their native resolution).
* **Patient-level splits.** Implemented and tested (`GroupShuffleSplit`), but MedMNIST and the Kaggle brain-MRI set do not expose patient ids, so patient disjointness cannot be *verified* for them; exact-duplicate images across splits are removed and reported.
* **Label collapsing.** Skin lesions: akiec, BCC, melanoma → malignant. Retina: DR grades 1-4 → DR.
* **Subgroup analysis** needs demographic/scanner metadata, which these public sets lack; the function is tested but cannot be demonstrated on real subgroups.
* **External validation** now covers chest X-ray (NIH ChestX-ray14, RSNA 2018, COVID-19 Radiography Database), brain MRI (figshare, de-duplicated against the training set) and skin lesions (BCN20000). The label definitions differ from the training sets, so absolute numbers are indicative, but the drops are large and consistent (see [docs/RESULTS.md](docs/RESULTS.md)).
* Datasets are research data; models were not validated prospectively or against clinicians.

## Headline findings (details in [docs/RESULTS.md](docs/RESULTS.md))

* Internal test accuracy: chest X-ray 0.90-0.93 (ensemble 0.95), brain MRI 0.70-0.82, skin lesion 0.56-0.75 (low F1: malignant is ~20 % of the data), retina 0.65-0.81.
* **Generalisation is poor**: chest models drop from AUC ≈0.96-0.98 internally to ≈0.61-0.68 on NIH external data (0.84-0.90 on RSNA 2018 for 64 px CNNs, 0.937 for the BiomedCLIP probe). On the independent Navoneel brain set, tumour-vs-none AUC is 0.86-0.95 but sensitivity at the default threshold is only 0.30-0.63 (specificity 1.0); the benign/malignant skin models reach AUC 0.55-0.74 on BCN20000 and the 7-diagnosis skin models 0.68-0.77 macro AUC.
* Models are **adversarially fragile** (PGD ε=4/255 cuts retina accuracy 0.79 → 0.47) and heatmap methods **disagree** and are weakly faithful on these 64 px models.
* OOD detection separates other modalities well (AUROC mostly >0.9; weak for some pairs, e.g. 0.54 for one skin-model/retina pair).
* Non-IID federated training hurts on chest X-ray (AUC 0.70 vs 0.95 IID-like); SimCLR helps slightly on chest, not on retina.
* `runs/` (checkpoints, ~0.8 GB) holds all trained models; regenerate with `scripts/train_all.py`.

## Known failure (partly fixed): brain MRI shortcut learning

User testing found a clear axial T1-contrast slice with a large frontal mass classified **No Tumor at 85-100 % by all six original 64 px brain models**, with no OOD or
uncertainty warning. Diagnosis: the nearest training images (pixel space) were almost all labelled *No Tumor*; axial slices of this appearance dominate that class, so the
networks leaned on view/appearance cues.
Action taken: brain models were retrained at **128 px on the full training set with stronger augmentation** (test accuracy 0.70-0.82 -> 0.84-0.92; DenseNet121 0.923, EfficientNet-B0 0.905).
Result on that image: DenseNet121, ViT-Tiny, EfficientNet-B0, MobileNetV2 and ResNet50 now say **Meningioma** (confidence 0.56-0.99); the **custom CNN (now removed from brain MRI; backups in `runs_backup/`) said No Tumor (98 % after a 12-epoch retrain; test accuracy 0.752 -> 0.837, but tumour->No-Tumor errors only fell 10.2 % -> 9.7 %)** with no warning.
This is one image, not a validation. Remaining risk: a single confident wrong model is not caught by the OOD/uncertainty checks, so use the multi-model comparison and treat disagreement as a stop sign.
A robust fix needs more varied tumour data (e.g. BraTS 2-D slices), view-balanced sampling and external validation. `scripts/check_image.py <task> <image>` runs one image through every model.
Old 64 px checkpoints are kept in `runs_backup/brain_mri_64px`.

Brain MRI now offers five models (the custom CNN was dropped for missing tumours); the brain ensemble uses those five.

## Open-source robustness additions (Dec 2026)

* **BiomedCLIP probe** (frozen Microsoft BiomedCLIP ViT-B/16 + linear head, 128 px; `python -m medvision.train_probe`) is available for every task. It was the best-generalising model on the external sets (e.g. RSNA chest AUC 0.937 vs 0.84-0.90 for the 64 px CNNs; BCN skin 7-class macro AUC 0.768).
* **Test-time augmentation** (now **on by default**: `tta=true` in `/predict`, checkbox in the dashboard; send `tta=false` to disable). Over 34 task/model pairs (400 test images each) it raised AUC in 30, accuracy in 22 and lowered ECE in 24: mean change +0.010 AUC, +0.010 accuracy, -0.007 ECE (full table in RESULTS.md; BiomedCLIP skin-7 calibration got slightly worse). It costs about 5-6 forward passes per image and adds an "unstable under small transformations" warning.
* **Adversarial fine-tuning** with `torchattacks` PGD (`python -m medvision.train_adv`) produces `<model>_adv` checkpoints (MobileNetV2, 3 epochs on 2,500 images) that appear automatically in the model lists. **Honest result:** it keeps clean accuracy about the same (brain MRI drops 0.91 → 0.85) and gives a small FGSM gain on some tasks, but 10-step PGD still drives accuracy to ~0-0.11 at ε=1-4/255, so these models are *not* adversarially robust; a real defence needs a much longer schedule at higher resolution on a GPU.
* **7-diagnosis skin task** (`skin_lesion_7`: actinic keratosis/Bowen, BCC, benign keratosis, dermatofibroma, melanoma, nevus, vascular) alongside the binary task. Macro AUC is about 0.92-0.93 but accuracy is only 0.63-0.70 with weak melanoma precision (~0.35) at 64 px, and it does **not** transfer to BCN20000 (accuracy 0.22-0.35).
* **Lung cropping** with `torchxrayvision` (`medvision/lungcrop.py`) was evaluated on the COVID-19 Radiography Database; it did not improve AUC consistently and shifts the operating point, so it is **not** applied by default.
* **Overlap finding:** the Kaggle brain-tumour training set already contains much of the figshare dataset (thumbnail correlation >= 0.9 with some training/val/test image for 82 % of figshare slices, >= 0.98 for 47 %; only 560 slices / 117 patients remain), so figshare is only used after de-duplication and reported as an upper bound.
* Not done / not possible here: **CheXpert** needs your own Stanford registration (agreement + emailed link); **CheXmask** needs PhysioNet credentialing; **COVID-Net** models are TensorFlow 1.x under AGPL-3.0, so only its public datasets/paper are used (no code copied); `pytorch-ood` is installed but its detectors were not benchmarked (the Mahalanobis/energy detectors remain the OOD method).
* Dataset previews are in `data/previews/` (`scripts/export_previews.py`, `scripts/export_isic_previews.py`, `scripts/export_figshare_previews.py`).

## AI-assisted brain CT/MRI reporting (new)

A **Reporting** page / `/reporting/*` API turns a DICOM study plus the patient's prior reports and notes into a source-attributed draft report, with voice or typed editing that asks for confirmation before any edit that could change laterality, numbers, negation or anatomy, consistency checks, critical-finding alerts, sign-off gating, an audit log and an optional plain-language summary. On-premise only. MRI gets AI-suggested (unverified) tumour-type findings; **CT has no image model** and stays radiologist-entered. Benchmarks are synthetic only. See [docs/REPORTING.md](docs/REPORTING.md); tests in `tests/test_reporting.py`; `python scripts/eval_reporting.py`.

## Credits

Datasets: MedMNIST v2 (PneumoniaMNIST, DermaMNIST/HAM10000, RetinaMNIST); Kaggle brain-tumour MRI (Nickparvar; Navoneel); figshare brain-tumour dataset (J. Cheng et al.); RSNA Pneumonia Detection Challenge 2018 (processed PNG copy on Kaggle by `iamtapendu`); COVID-19 Radiography Database (Chowdhury et al.; Rahman et al.); BCN20000 via the ISIC 2019 challenge archive (CC BY-NC); NIH ChestX-ray14 via ChestMNIST. COVID-Net (Wang et al., Sci. Rep. 2020) is cited as the source of the COVIDx dataset design; no COVID-Net code is included.

Dashboard visual system follows the design rules of [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0): neutral tinted surfaces, one accent colour,
hairline borders, 4 px spacing grid, tabular figures, no emoji icons or decorative gradients, one accent per chart. Other open-source components: PyTorch, timm, MedMNIST,
Albumentations, SHAP, LIME, FastAPI, Streamlit, Plotly, `torchattacks`, `open_clip` with Microsoft BiomedCLIP.
