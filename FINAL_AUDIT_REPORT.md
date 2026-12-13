# FINAL AUDIT — Pixels to Prognosis (IIT Madras), Round 2

**Scope:** independent audit of the existing, already-trained glioma-segmentation
pipeline and its submission artifacts. No retraining was performed; the best
checkpoint was not modified.

**Auditor method:** static code review + direct inspection of live artifacts
(checkpoint tensors, log CSVs, the 115-mask zip and the 92 saved validation
predictions). Metrics were **independently recomputed** from saved predictions
rather than trusted from the reported summary.

**Status vocabulary:** `PASS` = verified against artifacts · `FAIL` = verified
false / defective · `NEEDS VERIFICATION` = cannot be confirmed from available
artifacts.

---

## 0. Executive summary

| # | Area | Verdict |
|---|---|---|
| 1 | Model architecture / params / init / no-pretraining | **PASS** |
| 2 | Training logs & compute accounting | **PASS (with FAIL on one documentation claim)** |
| 3 | Evaluation-code correctness vs official spec | **PARTIAL** — Dice verified; official normalised HD95 **not implemented** |
| 4 | Anatomical consistency of 115 predictions | **PASS** (trivially; see note) |
| 5 | Prediction ZIP validity | **PASS** |
| 6 | Deliverable completeness | **PASS after this audit** (3 were missing, now generated) |
| 7 | Robustness experiments | **PARTIAL** — real but small (n=8), correctly caveated |
| 8 | Compute-budget (9 T4-GPU-hour) compliance | **NEEDS VERIFICATION** (trained on RTX 3050, not T4) |

Two substantive findings:

1. **Early-stopping monitor-key bug was ACTIVE during the training run** — the
   checkpoint was selected by `val_mean_dice`, **not** `val_dice_ET`. Both metrics
   peak at the same epoch (26), so the shipped checkpoint is unaffected, but the
   written claim "early stopping on validation ET Dice" is **inaccurate**.
2. **The official normalised HD95 score is not implemented**; only a clearly-flagged
   0–1 proxy exists. The reports correctly label it a proxy, but no official HD
   score can be reported.

---

## TASK 1 — Trained model verification

Evidence: `src/model.py`, `configs/config.yaml`, `checkpoints/*.pt` (loaded and
inspected directly).

| Item | Verified value | Verdict |
|---|---|---|
| Architecture | `UNet3D` ("unet"): double-conv blocks (Conv3d `bias=False` + `InstanceNorm3d(affine=True)` + LeakyReLU), MaxPool↓×4, ConvTranspose3d↑×4, 1×1 head | PASS |
| Learnable parameters | **12,703,660** (≈12.70 M) — matches state-dict element count exactly | PASS |
| Input / output dims | 4 in-channels → 4 out-logits; input patch 128×128×128; output logits (B,4,D,H,W) | PASS |
| Weight initialisation | Default PyTorch init only; **no explicit preload** | PASS |
| Pretrained weights / external data | `grep` for `pretrained / torch.hub / from_pretrained / monai.net / torchvision / download` → **0 hits**; the only `load_state_dict` calls load *local* checkpoints | PASS |
| Checkpoint metadata | `best_model.pt`: keys `{model, epoch=26, metrics, cfg}`; `last.pt`: `{model, epoch=38, metrics}` | PASS |
| Config / seed | seed **42** (`project.seed`), patch 128³, batch 1, grad-accum 8, epochs 40 | PASS |
| Loss | `DiceCELoss` = soft-Dice(foreground, bg excluded) + weighted CE `[0.2, 1.0, 1.0, 2.0]` | PASS |
| Optimizer | AdamW, lr 3e-4, weight-decay 1e-5 | PASS |
| LR schedule | `LambdaLR` cosine with 3-epoch linear warmup | PASS |

Caveats (not failures):
- `set_seed` seeds python/numpy/torch/CUDA but sets neither
  `torch.backends.cudnn.deterministic` nor DataLoader worker seeds → runs are not
  guaranteed **bitwise** reproducible.
- `build_model` ignores `depth` for `lightunet` override semantics in one branch;
  irrelevant for the shipped `unet` config.
- `config.training.checkpoint_metric: val_mean_dice` is **not read by any code**
  (the trainer uses `early_stopping.monitor`); a misleading dead key.

---

## TASK 2 — Training-log audit

Evidence: `logs/training.csv`, `logs/validation.csv`, `logs/experiments.csv`,
`logs/compute_log.csv`.

| Item | Verified value | Verdict |
|---|---|---|
| Actual epochs run | **38** (logged 1→38); config allows 40; stopped by early stopping | PASS |
| Best checkpoint epoch | **26** | PASS |
| Training wall-clock | Σ epoch_time ≈ **21,006 s = 5.84 h** | PASS |
| Idle/sleep contamination | epoch 7 = 8,378.9 s and epoch 29 = 1,554.2 s are clearly machine-sleep gaps (median normal epoch = 308 s) | PASS (documented) |
| Effective compute | ≈ **11,689 s ≈ 3.25 h** after removing the two idle gaps | PASS |
| GPU model | **NVIDIA GeForce RTX 3050 Laptop GPU** | PASS |
| GPU memory | **4.29 GB** (torch-reported) | PASS |
| Training sessions | `experiments.csv` records **1** full run | PASS |

### 2a. The `val_dice_et` vs `val_dice_ET` monitor bug — **ACTIVE, CONFIRMED**

`train.py` does `metric = metrics.get(monitor, metrics["val_mean_dice"])`. The
metrics dict emits the key `val_dice_ET` (capital `ET`). If `monitor` does not
match exactly, selection silently falls back to `val_mean_dice`.

Evidence it fell back during the run:

- `experiments.csv` records `best_metric = 0.89365`.
- `validation.csv` epoch 26: `val_mean_dice = 0.89365`, `val_dice_ET = 0.8782`.
- `0.89365` equals the **mean**, not the ET value ⇒ the recorded selection metric
  was `val_mean_dice`.

Consequence: the checkpoint was selected by **validation mean Dice**, NOT ET Dice.

Mitigating fact (verified): `argmax(val_dice_ET) = argmax(val_mean_dice) = epoch 26`,
so the **shipped checkpoint is identical either way**. The bug affects the accuracy
of the *documentation*, not the artifact.

Verdicts:
- Checkpoint content under the two policies → **PASS** (identical).
- Claim in `technical_report.md` §4 ("early stopping on validation **ET** Dice") and
  §6 ("selected on validation Dice") → **FAIL** (describes intent, not the run).
- Current config (`monitor: val_dice_ET`) is now correct for future runs → PASS.

### 2b. Compute-budget compliance (9 T4-GPU-hours) — **NEEDS VERIFICATION**

The run executed on a **4 GB RTX 3050 Laptop**, not a T4. The 9-hour budget is
defined for T4 training and **cannot be proven from these artifacts**. Effective
local compute was ≈3.25 h on the 3050; a T4 is generally faster, so compliance is
*plausible* but **unverified**. `logs/compute_log.csv` contains **only inference
rows** (no training-duration row) — the training time lives only in
`training.csv:epoch_time_s`.

---

## TASK 3 — Evaluation-code audit (`src/metrics.py`)

| Requirement | Implementation | Verdict |
|---|---|---|
| WT = labels 1+2+3 | `region_from_labels` → `isin([1,2,3])` | PASS |
| TC = labels 1+3 | `isin([1,3])` | PASS |
| ET = label 3 | `labels == 3` | PASS |
| Per-case Dice | `2·|∩| / (|P|+|G|)`, per patient, per region | PASS |
| Physical-space HD95 | `distance_transform_edt(..., sampling=spacing)`; 95th pct of the concatenated two directed surface-distance sets (medpy/BraTS convention) | PASS |
| **Official normalised HD95 score** | **Not implemented.** Only `hd_score = 1 − min(HD95,50)/50` — a **proxy**, stored as `hdscore_*` | **FAIL** (official formula absent) |
| Empty-region handling | both empty → Dice 1 / HD 0; one empty → Dice 0 / HD `inf` (proxy score 0) | PASS as coded |
| Lesion-wise sensitivity | fraction of GT connected components (26-conn) sharing ≥1 voxel with the prediction | PASS |
| FP component volume | Σ volume (mm³) of predicted components touching no GT voxel | PASS |

Independent recomputation (this audit):
- **Dice over all 92 val cases** recomputed from `predictions/val/*.nii.gz` vs GT →
  WT **0.8909**, TC **0.8386**, ET **0.7907**, mean **0.8401** — **exactly matches**
  `validation_summary.csv`.
- **HD95 / lesion-sens / FP** recomputed on 12 cases → **identical** to
  `hd95_results.csv` / `lesion_sensitivity.csv` / `false_positive_analysis.csv`.

Caveats / corrections:
- **Do not present `hdscore_*` as the official score.** It is a fixed-normaliser
  proxy; the reports label it as such (acceptable), but the columns invite
  misinterpretation.
- HD95 surface uses **26-connectivity** erosion; medpy's default is 6-connectivity.
  A convention difference, not an error.
- The "official empty-region policy (both-empty→1, one-empty→0)" is asserted from
  the brief; it is **not re-verified** against the live evaluation page →
  NEEDS VERIFICATION.
- `metrics.enforce_hierarchy` is a near no-op/misleading duplicate of the version in
  `postprocessing.py` (see §T4). Dead-ish code; harmless.

---

## TASK 4 — Anatomical-consistency audit (115 predictions)

| Check | Result | Verdict |
|---|---|---|
| Label values | union = {0,1,2,3}; **0** invalid | PASS |
| ET ⊆ TC ⊆ WT | **Structurally guaranteed** — any voxel labelled 3 is by definition in TC={1,3} and WT={1,2,3} | PASS (trivial) |
| Fully empty WT predictions | **0** | PASS |
| ET-empty predictions | **0** | PASS |
| Label 1 (necrosis) absent | 3 / 115 predictions contain no label-1 voxel | note |
| WT components per prediction | mean ≈ 4.0, max 27 (multi-focal, plausible) | PASS |
| Small / false-positive components | **Cannot be assessed on test** (hidden GT) — measured only on validation | NEEDS VERIFICATION |
| Missing enhancing regions | none empty; over-segmentation not assessable without GT | NEEDS VERIFICATION |

Note on `enforce_hierarchy`: it does **not** enforce the nesting (which is already
true by label semantics); `postprocessing.enforce_hierarchy` merely relabels predicted
edema that sits inside the core (`2→1`). The docstrings overstate the guarantee.
Verdict on the *operation*: PASS (harmless); on the *description*: minor FAIL.

---

## TASK 5 — Prediction-ZIP audit

Opened `predictions/predictions.zip` and the 115 files in `predictions/raw/`.

| Check | Result | Verdict |
|---|---|---|
| Entry count | **115** | PASS |
| Contains subfolders | **No** (all at archive root) | PASS |
| Duplicate names | **0** | PASS |
| All `.nii.gz` | **Yes** | PASS |
| IDs match `test_case_ids.csv` | 0 missing, 0 extra | PASS |
| Files readable as NIfTI | **115/115** | PASS |
| Shapes = 240×240×155 | **115/115** | PASS |
| Affine matches reference `t1n` | **115/115** (`atol=1e-3`) | PASS |
| Integer labels ⊆ {0,1,2,3} | **Yes** | PASS |

`src/verify_submission.py` independently returns **VALID SUBMISSION**.

---

## TASK 6 — Deliverable completeness

| # | Deliverable | Before | After |
|---|---|---|---|
| 1 | Final `.pt` checkpoint | present (`best_model.pt`, `last.pt`) | PASS |
| 2 | Complete Python source | present (16 modules) | PASS |
| 3 | Kaggle notebook | present, valid JSON, 18 cells | PASS |
| 4 | Training CSV | `logs/training.csv` | PASS |
| 5 | Validation CSV | `logs/validation.csv` + `validation_summary.csv` | PASS |
| 6 | Config + seed | `configs/config.yaml`, seed 42 | PASS |
| 7 | Compute log | present but **inference rows only** (no training row) | PARTIAL |
| 8 | `predictions.zip` | present, verified | PASS |
| 9 | Technical-report PDF | **missing** | **PASS — generated:** `reports/technical_report.pdf` |
| 10 | Kaggle writeup < 2,000 words | 741 words | PASS |
| 11 | Architecture diagram | **missing** | **PASS — generated:** `visualizations/architecture_diagram.png` |
| 12 | Training & validation curves | **missing** | **PASS — generated:** `visualizations/training_curves.png`, `visualizations/validation_curves.png` |
| 13 | GitHub README | present | PASS |

Generated this audit (from real logs/data only, no invented results):
- `reports/technical_report.pdf` (rendered from the existing report).
- `visualizations/architecture_diagram.png` (schematic of the actual 3D U-Net).
- `visualizations/training_curves.png` (loss + LR from `training.csv`).
- `visualizations/validation_curves.png` (WT/TC/ET/mean Dice from `validation.csv`,
  best-epoch line at 26).

Word-budget check at audit time: technical report ≈1,460 words; Kaggle writeup 741
words — both within limits. (Updated after documentation corrections: report
≈1,911 words; writeup ≈832 words — still within 2,000.)

---

## TASK 7 — Robustness audit

Evidence: `src/quality_control.py::run_robustness`, `reports/robustness_results.csv`.

| Item | Value |
|---|---|
| Cases | **8** (`val_ids[:8]`) |
| Perturbations | missing modality (zero **t2f** channel), Gaussian noise σ=0.3, intensity shift ×1.3 +0.2, misalignment (roll **t1n** by 3 voxels) |
| Applied to | the **already normalised** padded tensor (post z-score) |
| Evaluation | mean Dice (WT/TC/ET) only; no HD95, no lesion-sens; vs a `clean` reference |

| Corruptions | WT | TC | ET | Mean |
|---|---|---|---|---|
| clean | 0.879 | 0.914 | 0.876 | 0.890 |
| noise | 0.865 | 0.907 | 0.869 | 0.881 |
| intensity shift | 0.879 | 0.914 | 0.876 | 0.890 |
| misalignment | 0.872 | 0.907 | 0.870 | 0.883 |
| missing modality | 0.671 | 0.802 | 0.776 | 0.750 |

Limitations (must accompany any claim):
- **n = 8**, same 8 patients for every variant → no independent test, no CIs.
- Single random draw for the noise variant (no repetition).
- The 8 cases are the first 8 of the validation split and lie **inside the
  early-stopping monitoring subset** (`val_subset = 10`) → mild selection optimism.
- Perturbations act on normalised intensities, not raw acquisitions.
- "Clean" here (0.890) is the mean over 8 easy cases, **not** the 92-case headline
  (0.840) — the two must not be conflated.

Verdict: **PARTIAL / PASS-with-caveat** — the experiment is real and reproducible,
but it does **not** support claims of clinical robustness. The reports label it as a
small synthetic study (correct).

---

## TASK 8 — Consolidated findings

### Verified results (independently recomputed)

| Metric | WT | TC | ET | Mean |
|---|---|---|---|---|
| Dice (mean, n=92) | 0.8909 | 0.8386 | 0.7907 | 0.8401 |
| Dice (median) | 0.9215 | 0.9287 | 0.8876 | 0.9082 |
| HD95 mm (mean) | 10.45 | 6.06 | 5.71 | — |
| Lesion sensitivity | 0.745 | 0.820 | 0.750 | — |
| FP volume mm³ (mean) | 1232 | — | 421 | — |

Independently reproduced from `predictions/val` (Dice, all 92) and spot-checked for
HD95/lesion-sens/FP (12 cases) — all matched the shipped CSVs exactly.

### Unverified claims

- 9 T4-GPU-hour compliance (trained on RTX 3050; not on a T4).
- "Official" empty-region policy semantics (asserted, not checked against the page).
- Any official normalised-HD95 number (formula unpublished; only a proxy exists).
- Per-lesion false-positive / sensitivity behaviour **on the hidden test set**.
- Bitwise reproducibility (cudnn.deterministic and worker seeding not set).

### Technical bugs / defects

| ID | Severity | Description |
|---|---|---|
| B1 | Medium | Early-stopping monitor-key casing mismatch → run selected on `val_mean_dice`, not `val_dice_ET`. Artifact unaffected (same epoch); **documentation claim is wrong**. Config since fixed. |
| B2 | Medium | Official normalised HD95 score not implemented; `hdscore_*` is a fixed-normaliser proxy. |
| B3 | Low | `config.training.checkpoint_metric` is dead (never read). |
| B4 | Low | `logs/compute_log.csv` never records training time (inference only). |
| B5 | Low | `metrics.enforce_hierarchy` is a misleading near no-op duplicating `postprocessing.enforce_hierarchy`; docstrings overstate the guarantee. |
| B6 | Low | `config.validation.hd95_fully_connected_first` is unused. |
| B7 | Low | HD95 surface uses 26-connectivity vs medpy's 6-connectivity default (convention difference). |

### Compute-budget compliance — **NEEDS VERIFICATION**

Local wall 5.84 h (incl. two machine-sleep gaps) / ≈3.25 h effective on a 4.29 GB
RTX 3050. No evidence establishes a T4-hours figure.

### Evaluation correctness — **PARTIAL PASS**

Region defs, per-case Dice, physical-space HD95, lesion sensitivity and FP volume are
implemented correctly and were independently reproduced. The **official normalised
HD95 score is absent**.

### Prediction ZIP validity — **PASS**

115 files, exact ID match, root-level, no duplicates, readable, 240×240×155, affine
match, labels ⊆ {0,1,2,3}.

### Missing submission requirements — **resolved**

Technical-report PDF, architecture diagram and training/validation curves were
missing; all three have now been generated from real artifacts.

### Recommended corrections (no retraining needed)

1. Correct the report/README wording: the checkpoint was selected by **validation
   mean Dice** (monitor-key fallback); note that ET and mean Dice peak at epoch 26,
   so the artifact is unchanged.
2. Label `hdscore_*` everywhere as a **non-official proxy**, or remove it from the
   headline; never cite it as the official HD95 score.
3. Append a training row (wall/effective seconds, GPU, VRAM) to
   `logs/compute_log.csv` from `training.csv`.
4. Remove/repair the dead key `checkpoint_metric` and the unused
   `hd95_fully_connected_first`; de-duplicate `enforce_hierarchy`.
5. If an official figure is required, obtain the published HD95 normalisation and
   empty-region specification and re-implement before quoting.
6. To strengthen robustness claims, expand beyond n=8 and use held-out cases outside
   the monitoring subset.

### Compliance with audit constraints

- No retraining; `best_model.pt` / `last.pt` were only read, never written, by this audit.
- No fabricated results — every number above was measured in this audit.
- No competition data published or exported outside the workspace.
- The project is **not** declared complete: three items remain
  (compute-budget compliance, official HD95 score, test-set FP/lesion behaviour)
  marked **NEEDS VERIFICATION**.
