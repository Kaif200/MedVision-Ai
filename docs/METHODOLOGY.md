# MedVision AI - Research methodology and technical documentation

Status: research prototype. Numbers are in [RESULTS.md](RESULTS.md) (generated from the checkpoints in `runs/`).

## 1. Problem and scope
Four independent imaging tasks, each with its own dataset and its own set of models: chest X-ray (Normal/Pneumonia), skin lesion
(Benign/Malignant), retinal fundus (No DR/DR), brain MRI (glioma / meningioma / no tumour / pituitary). The system outputs class
probabilities, uncertainty, an OOD flag and an explanation. It does not localise disease and makes no clinical claims.

## 2. Data
| Task | Source | Notes |
|---|---|---|
| chest_xray | PneumoniaMNIST (MedMNIST v2; Kermany pediatric CXR) | official split; 64×64 |
| skin_lesion | DermaMNIST (HAM10000 / ISIC) | 7 classes → binary: akiec, bcc, mel = malignant |
| retina_dr | RetinaMNIST (DeepDRiD) | 5 DR grades → No DR vs DR |
| brain_mri | Kaggle "Brain Tumor MRI Dataset" (Figshare + SARTAJ + Br35H) | official Training/Testing folders |
| external | ChestMNIST (NIH ChestX-ray14): Pneumonia vs No-Finding | external validation of the chest models |

BraTS and the full-resolution ISIC/NIH archives are not bundled (size, licences/registration); the loader architecture
(`data.py`, `source: folder`) accepts any ImageFolder-style dataset, including them after conversion to 2-D slices.

**Leakage control.** (1) Official held-out test splits are never used for training, model selection or calibration. (2) Validation for
folder datasets is carved from Training using `GroupShuffleSplit` on patient id when an id regex is configured (unit-tested for disjointness).
(3) Byte-identical images present in a held-out split are removed from train/val *after preprocessing*; counts are logged in `metrics.json`
(brain MRI: 152 train + 15 val duplicates removed; chest: 10). (4) `verify_no_leakage` re-checks patient overlap and duplicates for every run.
Limitation: neither MedMNIST nor the brain MRI set provides patient ids, so patient-level disjointness is not verifiable there.

## 3. Preprocessing and augmentation
Deterministic stage (same code at training and inference - `preprocess.preprocess_uint8`): resize (area/cubic) → grayscale-replication for
greyscale modalities → non-local-means denoising (X-ray, MRI) → CLAHE (X-ray, MRI, fundus; on the L channel for colour) → ImageNet normalisation.
Stochastic stage (training only, Albumentations): rotation/scale/translation, brightness-contrast, light Gaussian noise, and flips **only where
anatomically sensible** (config `aug`): no flips for chest X-ray (cardiac side), horizontal only for brain MRI, all flips for dermoscopy/fundus.
Class imbalance: class-weighted cross-entropy (default), or weighted sampling (`--imbalance sampler`) - never both.

## 4. Models and training
Custom CNN: 4 × [Conv-BN-ReLU ×2, max-pool, Dropout2d], adaptive pooling, FC-256, dropout, FC, softmax. Transfer learning (timm, ImageNet weights,
full fine-tuning): ResNet50, EfficientNet-B0, DenseNet121, MobileNetV2, ViT-Tiny/16 (position embeddings interpolated to the input size).
All models: AdamW, one-cycle LR, gradient clipping, best epoch by validation loss, identical seeded data. Inputs are 64×64 and schedules are short
so that a CPU run completes; this depresses pretrained models (designed for 224 px) and is the main reason the custom CNN is competitive.

## 5. Evaluation
Computed on the held-out test set from calibrated probabilities (`metrics.py`): accuracy, precision, recall = sensitivity, specificity (one-vs-rest),
F1, ROC-AUC (OvR macro for multiclass), average precision, confusion matrix, ROC/PR curves. 95 % CIs: percentile bootstrap over test images
(500–1000 resamples). Calibration: ECE (10 bins), Brier, reliability curves; **temperature scaling** fitted on validation logits only. For binary tasks the headline
precision/recall/F1 refer to the positive class (pneumonia / malignant / DR). Subgroup analysis: `subgroup_metrics(y, probs, groups)`; not demonstrable on these datasets (no metadata).

## 6. Explainability
* **Grad-CAM** (Selvaraju 2017) and **Grad-CAM++** (Chattopadhay 2018) implemented from the definition via a forward hook on the last spatial layer and
`autograd.grad`; ViT tokens are reshaped to a grid. **SHAP**: `GradientExplainer` (expected gradients) with stored background images. **LIME**: superpixel
perturbation with a quickshift segmentation, surrogate weights painted back onto segments.
* Explanations are computed at model-input resolution and upsampled; every UI, API and PDF surface states that they are model explanations, not disease locations.
* **Evaluation of explanations** (`research/consistency.py`): inter-method Spearman correlation and top-20 % IoU; stability under σ=3 noise; cross-architecture agreement;
**deletion faithfulness** (probability drop when the top-20 % region is occluded vs. a random region). Results show explanation methods disagree substantially and
Grad-CAM-type maps are only weakly faithful on the 64 px models - heatmaps should be read as hypotheses, not evidence.

## 7. Uncertainty, OOD, validation
* Input validation: extension whitelist, real-decode check, content/extension match, size limits, blank-image rejection, EXIF stripping by re-encoding, modality sanity check (colour in a greyscale task).
* Predictive uncertainty: MC-dropout (default 20 passes) → predictive entropy, aleatoric (expected entropy), epistemic (mutual information). Warnings for confidence < 0.70, high entropy, high epistemic uncertainty.
* OOD: class-conditional Gaussian (shared, shrunk covariance) in penultimate-feature space; score = min Mahalanobis distance; threshold at the 95th percentile of *validation* scores. Energy score is also reported. Measured by AUROC against noise and other modalities.

## 8. Research extensions
Ensembling (soft vote of all trained models, identical test set), robustness (Gaussian noise/blur, brightness, contrast, JPEG × 3 levels), adversarial robustness (FGSM, 10-step PGD, L∞ ε ∈ {1,2,4}/255),
external validation (NIH), federated simulation (FedAvg, 5 clients, Dirichlet α=100 vs 0.3, weights-only exchange, no privacy accounting/secure aggregation),
self-supervised SimCLR pre-training of the custom CNN (modality-safe augmentations, NT-Xent) evaluated at 5/10/25 % of labels vs. training from scratch, Vision Transformer (ViT-Tiny) as a first-class model.
Caveat: evaluations use subsets (150–300 test images) for cost; SSL/FL runs are single-seed and short, so small differences are within noise.

### 8b. Open-source robustness additions
* **Frozen medical backbone (BiomedCLIP, `open_clip`)**: ViT-B/16 vision tower pre-trained on 15 M biomedical image-text pairs (Microsoft); inputs are re-normalised with CLIP statistics and resized to 224 inside the module; only a linear head is trained (features are extracted once and cached; horizontal-flip copies where the task allows flips). Checkpoints store only the head.
* **Test-time augmentation**: identity, ±6° rotations, 0.93×/1.07× zoom and h-flip only where the task's augmentation policy allows it; calibrated probabilities are averaged, and agreement across views is an additional stability warning.
* **Adversarial fine-tuning**: PGD (ε=2/255, 3 steps, `torchattacks`) on MobileNetV2, mixed clean/adversarial batches, saved as `<model>_adv`.
* **External sets** (never used for training or selection): NIH ChestX-ray14, RSNA Pneumonia 2018 (opacity vs normal), COVID-19 Radiography Database, figshare brain tumours (de-duplicated against the training set by 24×24 thumbnail correlation < 0.9; patient ids available, so patient-level aggregation is reported), Navoneel brain MRI, BCN20000 (HAM10000-derived ISIC images excluded through the `lesion_id` prefix). Label definitions differ from the training sets (e.g. AK/SCC → actinic keratosis group, lung opacity vs pneumonia), so absolute numbers are indicative.
* **Lung cropping** (`torchxrayvision` ChestX-Det PSPNet, lungs bounding box + 6 % margin, fallback to the full image) was evaluated as a robustness aid for chest X-rays. It did not improve AUC consistently and shifted the operating point, so it is not part of the default pipeline.
* **Finding on dataset overlap**: the Kaggle brain-tumour set is composed partly of figshare images; an apparently excellent figshare result (DenseNet121 slice accuracy 0.99) was therefore contaminated, and only the de-duplicated subset is reported.
* **Not used**: COVID-Net code/models (TensorFlow 1.x, AGPL-3.0; only the dataset/paper are cited), CheXpert (needs the user's own Stanford registration), CheXmask (PhysioNet credentialing), `pytorch-ood` detectors (installed, not benchmarked).

## 9. System architecture
`Streamlit UI → FastAPI → {Registry(loaded Predictors), SQLAlchemy DB, file store}`; training jobs run in a background thread (one at a time). History and
feedback (clinician-confirmed class) go to the DB and drive the monitoring page (confidence drift, OOD rate, live accuracy). PDF reports (ReportLab) contain
result, model version, uncertainty, explanations, held-out performance with CIs and the disclaimer. Each checkpoint stores the weights, class list, temperature,
OOD statistics and a version string `model-date-hash`.

## 10. Testing
`pytest tests` (≈40 tests): validation rejects, preprocessing determinism, augmentation policy, patient-level split disjointness, duplicate detection, hand-computed metrics,
bootstrap CI, calibration, temperature scaling, Mahalanobis OOD, end-to-end training of two architectures, Grad-CAM/++ (CNN and ViT), SHAP, LIME, deletion faithfulness,
ensemble, adversarial monotonicity, FedAvg, SimCLR loss, and the whole REST API (predict, explain, compare, history, feedback, PDF, stats, errors, training job).
Tests use a synthetic task so they need no network; the real datasets are exercised by the training scripts.

## 10b. Reporting workflow

The brain CT/MRI reporting module (DICOM ingest, history extraction, provenance-tagged drafts, voice-edit safety, consistency checks, sign-off) is described in [REPORTING.md](REPORTING.md), including its synthetic-only benchmark and limits.

## 11. Known limitations and ethics
Not clinically validated; low resolution; pediatric-only chest data; public datasets with known label noise and dataset-specific shortcuts (e.g. scanner/text artefacts) that
models and saliency maps can exploit; no demographic fairness analysis possible; adversarially fragile (see PGD results); API has no authentication; do not process identifiable patient data
without proper safeguards.
