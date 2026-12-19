# Pixels to Prognosis — Round 2
## Technical Report: 3D Glioma Sub-region Segmentation

**Task.** Segment four co-registered MRI channels (T1-native, T1-contrast, T2-weighted,
T2-FLAIR) into three nested glioma sub-regions — whole tumour (WT = 1∪2∪3), tumour core
(TC = 1∪3) and enhancing tumour (ET = 3) — plus background (0), on a common
240×240×155 / 1 mm isotropic grid.

**Data.** 457 labelled training cases, 115 hidden test cases. Patient-level split →
365 train / 92 validation (no leakage).

**Constraints honoured.** No pretrained weights (all parameters randomly initialised),
no external data, all 115 test IDs predicted, outputs preserve the original NIfTI
geometry/orientation/affine with integer labels 0–3.

**Final delivered system.** Softmax ensemble of **two 3D U-Nets — M1 (base 24) + M2
(base 32)** — with flip test-time augmentation (TTA) and a tuned region-decision
post-processing recipe. Held-out rubric score **73.58 / 85**; submission
`predictions.zip` = 115 masks, verified VALID.

---

## 1. How we approached the problem, and why (Clarity of thought process)

### 1.1 Framing

The rubric is not a single Dice number. It scores **three regions separately** (WT 20,
TC 20, ET 25), plus **lesion-wise sensitivity** (10) and **false-positive control** (10).
That decomposition drove every decision: a change was kept only if it improved the
**weighted rubric total**, not if it merely nudged voxel overlap.

The score itself is the mean over patients, per region, of the composite

```
S_region = mean_cases ( Dice + S_HD ) / 2          # 0–1
points   = region_weight × S_region
lesion   = 10 × mean_cases(lesion_sens_WT)
FP       = 10 × mean_cases( clip(1 − FP_vol_WT / 10 000 mm³, 0, 1) )
```

where `S_HD = 1 − min(HD95, 50)/50 mm` is a **documented fixed-normaliser proxy** for the
boundary term (the competition's official HD normalisation lives on its Evaluation page
only and is not reproduced here).

### 1.2 Strategy

We reasoned that three levers dominate this rubric:

1. **ET is the hardest and best-paid region** (25 pts, thin enhancing ring) → protect ET.
2. **Lesion sensitivity and FP control (20 pts) reward consistency**, not per-voxel
   precision → prefer conservative, well-shaped masks over aggressive expansion.
3. **Variance, not bias, is the bottleneck** (std of ET Dice ≈ 0.25 vs mean 0.81) →
   averaging independent models should be the most reliable gain.

We therefore trained two U-Nets at different capacities and **ensembled their softmax
probabilities before thresholding**, then added TTA and a region-decision rule. Every step
was validated on the same 92-patient split and logged as a rubric score, producing the
ladder in §3.1. This is an *ensemble-and-calibrate* approach: the network produces
probabilities; a small, interpretable decision layer converts them into labels to maximise
the specific competition objective.

### 1.3 End-to-end pipeline

`inspect → preprocess (+cache) → patient-stratified split → train M1 & M2 →
cache softmax probs (with TTA) → softmax ensemble → region-decision labels →
anatomical post-processing → verify → predictions.zip`

Every stage is a scripted, re-runnable step with CSV logs (§4).

---

## 2. Design choices and why (Justification)

### 2.1 Preprocessing — shaped by the data, not by habit

| Choice | Motivation |
|---|---|
| **No resampling** | All 457+115 volumes are already co-registered, skull-stripped, 240×240×155, 1 mm isotropic, LPS. Resampling would only introduce interpolation artefacts into thin ET rings — pure downside. |
| **Percentile clip (0.5–99.5 of non-zero voxels)** | MRI has scanner-specific bright outliers; clipping removes them without touching the tumour signal range. |
| **Per-modality non-zero z-score, background pinned to 0** | Each sequence has a different dynamic range, so per-channel standardisation is required for a shared encoder. Keeping the skull-stripped background at exactly 0 preserves the "outside brain" signal and stops it from biasing statistics. |
| **Brain bounding-box crop (margin 4)** | Background is ≈98.9 % of each volume; cropping the union-of-modalities bounding box removes ~85 % of empty space, so a 128³ patch is mostly brain. Aggressive spatial warps are deliberately **not** used — they damage the nested topology (ET⊆TC⊆WT). |
| **Invertible crop/pad record + float16 `.npz` cache** | Predictions must be written back on the exact original grid; the offset record guarantees that. The cache (572/572 built, 0 errors) cuts ~46 GB of re-reads per epoch. |

**Data-layout blocker (documented so reproduction does not silently fail):** in 101/457
train and 16/115 test cases a volume is stored as a *directory* named `*.nii` holding the
real file one level down, and the manifest advertises `.nii.gz` while files are `.nii`. A
resolver in [utils.py](../src/utils.py) (`_find`, `resolve_case_files`) was required to load
the data at all.

### 2.2 Architecture

A **from-scratch 3D U-Net** ([model.py](../src/model.py)): 4 input channels → 4-class
logits, encoder depth 4, `Conv3d → InstanceNorm(affine) → LeakyReLU(0.01)` blocks,
`MaxPool3d(2)` down, transposed-conv upsampling with skip connections, 1×1 head, dropout 0.

- **Why from-scratch:** competition rule — no pretrained weights.
- **Why 3D U-Net:** the target is a 3D nested shape with strong local boundary cues; U-Net's
  skip connections recover the fine ET ring that a deep stride pyramid loses.
- **Why two capacities (base 24 = 12.70 M, base 32 = 22.58 M):** the winner of our pilot was
  base 24 (fits 4 GB), but a *different* capacity makes a genuinely decorrelated ensemble
  member. M1 and M2 disagree on exactly the hard, low-confidence cases, which is where
  averaging pays off (see §3).
- **Why 128³ patches / depth 4:** pilot-measured VRAM (96³/b2/base16 = 1.18 GB; 128³/b2/base16
  = 2.68 GB; 128³/b1/base24 = 2.09 GB peak) confirmed 128³/base24 trains inside 4 GB while
  still seeing enough context around a 128-voxel window.

### 2.3 Loss and optimisation

- **Loss = soft Dice (foreground only) + class-weighted cross-entropy**, weights
  `[0.2, 1.0, 1.0, 2.0]`. The background weight is dropped (it is ~99 % of voxels) and **ET is
  up-weighted to 2.0** because ET carries the largest point weight and is the tie-breaker.
- **AdamW, lr 3e-4, cosine decay, 3-epoch warmup, weight decay 1e-5**, dropout 0.
- **AMP + gradient accumulation (effective batch 8) + grad-clip 1.0** — the only way to train
  a 3D U-Net on a 4 GB GPU without collapsing the effective batch.
- **Foreground/ET-biased patch sampling** (70 % of patches centred on tumour) counters the
  extreme class imbalance far better than loss weighting alone.
- **Early stopping (patience 12), monitor = validation mean Dice.** M1 peaked at epoch 26,
  M2 at epoch 34 — the *same* metric choice for both, so the ensemble is apples-to-apples.

### 2.4 Inference and decision layer

`sliding_window_inference` (128³ window, 0.5 overlap, Gaussian weighting) under AMP, plus
**flip TTA (identity + per-axis flips → 4 passes)**, softmax-averaged per model, then averaged
**across the two models**.

The network's raw argmax is *not* used. Instead labels come from an explicit, tunable
**region-decision rule** — three independent probability thresholds combined as
ET(3) > core(1) > edema(2):

```
WT = (p1+p2+p3) > 0.35      # whole tumour
TC = (p1+p3)     > 0.50     # tumour core
ET =  p3         > 0.60     # enhancing (highest bar — most FP-prone)
```

Then anatomical post-processing: **distance filtering (max_far_mm = 10)**, **ET component
size filtering (min_size_et = 30 voxels)**, keep-largest-component, and a final
**hierarchy enforcement (ET ⊆ TC ⊆ WT)**. Rationale: the sensitivity/FP terms are scored at
the *lesion* level, so isolated specks are penalised as false positives while small true ET
nubs must be preserved — hence a high ET threshold paired with a small, ET-only size floor
rather than a blanket morphological opening.

**Key insight from the ablation:** raising the ET bar to 0.60 and removing far-flung
components *cost* raw mean Dice (WT 0.896 → 0.890) but *raised the rubric total* (73.37 →
73.58) by improving FP control and ET reliability — the intended optimisation target.

---

## 3. Results and where the model fails (Analysis of results)

All numbers are on the held-out **92-patient** split, checkpoint M1 = epoch 26,
M2 = epoch 34. HD95 is in physical millimetres; the empty-region policy is
(both empty → 1, one empty → 0).

### 3.1 Ablation — every step was accepted only if the rubric total improved

| Stage | Total /85 | S_WT | S_TC | S_ET | Lesion (10) | FP (10) |
|---|---|---|---|---|---|---|
| M1 alone (no TTA) | 71.49 | 0.860 | 0.853 | 0.824 | 7.45 | 9.18 |
| M1 + TTA | 71.90 | 0.873 | 0.856 | 0.827 | 7.40 | 9.24 |
| M2 + TTA | 73.10 | 0.894 | 0.863 | 0.846 | 7.07 | 9.74 |
| M1 + M2 ensemble (no TTA) | 73.20 | 0.896 | 0.863 | 0.846 | 7.16 | 9.71 |
| M1 + M2 ensemble + TTA | 73.37 | 0.896 | 0.866 | 0.848 | 7.16 | 9.77 |
| **+ tuned region recipe (shipped)** | **73.58** | 0.890 | 0.866 | 0.849 | **7.50** | 9.72 |

Reading: TTA gives a small but consistent gain; **swapping in the base-32 M2 (+1.2 pts) and
ensembling (+0.1–0.3 pts) are the dominant levers**; the tuned recipe trades a sliver of WT
overlap for the best lesion-sensitivity/FP balance. The final recipe is the maximum of this
ladder.

### 3.2 Per-region validation results (shipped recipe, n = 92)

| Metric | WT | TC | ET |
|---|---|---|---|
| Dice — mean | **0.8906** | **0.8462** | **0.8074** |
| Dice — median | 0.9222 | 0.9371 | 0.8928 |
| Dice — std | 0.1154 | 0.2297 | 0.2459 |
| HD95 (mm) — mean over finite | 5.98 | 4.95 | 4.34 |
| HD95 (mm) — median | 2.45 | 2.00 | 1.00 |
| HD95 — infinite cases | 0 | 2 | 3 |
| Lesion sensitivity — mean | 0.750 | 0.795 | 0.678 |
| FP volume (mean, mm³) | 650 | — | 239 |
| Zero-Dice cases | 1 | 3 | 4 |

Mean Dice (all regions) = **0.8480** (median 0.9146, std 0.1657).

**What the distribution says.** For every region the *median* is far above the *mean*
(WT 0.922 vs 0.891; ET 0.893 vs 0.807). The typical patient is segmented well; the mean is
pulled down by a **minority of hard cases**, not by a systematic offset. WT is the most
stable region (std 0.115); ET is the most variable (std 0.246), exactly as expected for a
thin, often-disconnected ring.

### 3.3 Honest failure analysis — where and why the model loses points

1. **Satellite / multi-focal tumours cap lesion-sensitivity.** Ground-truth WT has a mean of
   **3.36 connected components per case, up to 21**. Our detector misses at least one GT
   component in **40 of 92 cases**, so WT lesion sensitivity saturates near **0.75** and
   ET near **0.68**. This is intrinsic to the *rubric's own definition* of a "lesion" (every
   connected component counts, however small) combined with the FP penalty for chasing
   specks — the two terms pull against each other. It is the single largest reason the total
   is not higher, and it is a data/label-definition effect, not a training failure.
2. **ET thin-ring instability.** ET median Dice is 0.893 but mean 0.807 with std 0.246, and
   **4 cases score Dice 0** with **3 infinite HD95** — the model either fails to find a
   faint enhancing ring or fills a region the GT leaves empty. For a ring only a few voxels
   thick, a one-voxel boundary error moves Dice by several points; the high ET threshold
   (0.60) that protects FP control also makes the model *miss* the faintest rings.
3. **Region-presence errors dominate the worst cases.** 3 TC and 4 ET zero-Dice cases are
   concentrated where the region is small or absent in the GT. The (one-empty → 0) policy
   scores these harshly, and they are the tail that drags the means down. 20/457 training
   cases have no enhancing tumour at all, so ET absence is under-represented.
4. **Core-vs-edema confusion at the TC boundary.** TC mean 0.846 / median 0.937 shows a
   similar minority tail (std 0.230): a handful of cases have necrotic core and edema
   bleeding into each other, where the single-channel intensity cues are genuinely ambiguous.

**Net:** the model is reliable on typical cases (median Dice ≈ 0.89–0.94 across all three
regions) and loses most of its points on a hard minority whose difficulty is traceable to
multi-focal labels and thin-ring geometry.

---

## 4. Reproducibility and compute reporting

### 4.1 Hardware and environment

| Item | Value |
|---|---|
| GPU | **NVIDIA RTX 3050 Laptop GPU — 4.29 GB VRAM** |
| System RAM | 15.8 GB |
| Framework | PyTorch 2.7.1 + CUDA 11.8, MONAI (sliding-window inference), NumPy/SciPy `ndimage` |

> **Honesty note on budget.** The advertised allowance is 9 T4-GPU-hours. **This run did *not*
> execute on a T4** — it ran on the 4 GB RTX 3050 above. No defensible T4-hour conversion
> exists from the logs, so **9 T4-hour compliance is reported as *unverified* and is not
> claimed.**

### 4.2 Training time (per session and total)

| Model | Architecture | Params | Epochs (best) | Effective GPU time | Wall-clock (incl. sleep) |
|---|---|---|---|---|---|
| **M1** | 3D U-Net, base 24, depth 4 | 12.70 M | 36 run (best **26**) | **3.08 h** (11 073 s) | 5.84 h |
| **M2** | 3D U-Net, base 32, depth 4 | 22.58 M | 40 run (best **34**) | **3.67 h** (13 208 s) | 3.67 h |
| **Total** | — | — | 76 epochs | **≈ 6.75 h** | ≈ 9.5 h |

"Effective GPU time" = sum of logged per-epoch times; the two M1 wall-clock gaps
(≈2.33 h at epoch 7, ≈0.43 h at epoch 29) are machine-sleep intervals removed from the
compute figure. Per-epoch time is ≈300–390 s. All figures are logged, not estimated
(`logs/training.csv`, `logs/m2/training.csv`, `logs/compute_log.csv`).

### 4.3 Inference time

| Setting | Throughput |
|---|---|
| Single model, no TTA | **1.94 s/case** (115 cases in 223.2 s) |
| Single model, + flip TTA (~4 passes) | ≈ **7.1 s/case** (M1), ≈ 7.7 s/case (M2) |
| Full ensemble (2 models × TTA), 115 test cases | ≈ **28 min** total |

### 4.4 Configuration and seed

| Setting | Value |
|---|---|
| Seed | **42** (Python/NumPy/Torch; deterministic split) |
| Patch / batch / grad-accum | 128³ / 1 / 8 (effective batch 8) |
| Epochs allowed / lr schedule | 40 / AdamW 3e-4, cosine, 3-epoch warmup, wd 1e-5 |
| Loss | soft Dice (fg) + CE, class weights `[0.2, 1.0, 1.0, 2.0]` |
| Precision / clipping | AMP / grad-clip 1.0 |
| Split | patient-level, stratified by WT-volume quartile × ET presence → 365 / 92 |
| Val monitor | validation mean Dice (patience 12) |
| Decision thresholds | WT 0.35, TC 0.50, ET 0.60 |
| Post-processing | max_far 10 mm, min_size_ET 30 vox, keep-largest, ET⊆TC⊆WT |

### 4.5 Reproduce it

```bash
# 1) preprocess + cache                      # 2) patient-level split (seed 42)
python src/build_cache.py                    python src/make_splits.py
# 3) train both models (config sets seed=42) # 4) cache softmax probs with TTA
python src/train.py --config configs/config.yaml
python src/run_experiment.py --stage infer --checkpoint checkpoints/best_model.pt    --tag probs_base_tta --tta
python src/run_experiment.py --stage infer --checkpoint checkpoints/m2/best_model.pt --tag probs_m2_tta   --tta
# 5) ensemble + region recipe -> validate    # 6) apply the same recipe to the 115 test cases
python src/run_experiment.py --stage eval --probs probs_base_tta,probs_m2_tta --split val \
    --decision region --wt-thresh 0.35 --tc-thresh 0.50 --et-thresh 0.60 \
    --max-far-mm 10 --min-size-et 30 --keep-largest
python src/run_experiment.py --stage apply --probs probs_base_tta,probs_m2_tta --split test \
    --decision region --wt-thresh 0.35 --tc-thresh 0.50 --et-thresh 0.60 \
    --max-far-mm 10 --min-size-et 30 --keep-largest --out predictions/raw
# 7) verify the submission
python src/verify_submission.py   # -> VALID: 115/115 ids, shapes/affines match, labels ⊆ {0,1,2,3}
```

Repository layout:

```
configs/config.yaml        single source of truth (seed 42)
src/  utils · data_validation · preprocessing · build_cache · make_splits · model
      losses · augmentations · dataset · train · metrics · rubric · validate
      postprocessing · inference · quality_control · verify_submission · run_experiment
checkpoints/  best_model.pt (M1) · m2/best_model.pt (M2)
experiments/  probs_* (cached softmax) · eval_* (rubric.json + per_case.csv)
logs/  training.csv · m2/training.csv · compute_log.csv · validate.log · inference_test.log
reports/  technical_report.md/.pdf · input_qc.csv · robustness_results.csv
predictions/  predictions.zip (115 masks, flat archive)
```

### 4.6 Submission verification

Independent validation of the masks **inside the ZIP**: 115/115 expected IDs present, 0
missing/malformed, every mask matches the reference shape and affine, labels observed ⊆
{0,1,2,3}, and the archive holds exactly 115 entries. Result: **VALID**.

---

## 5. Limitations (stated honestly)

- **Compute budget is unverified.** The final run used a 4 GB RTX 3050 Laptop GPU, not a T4;
  the 9-T4-hour allowance is therefore *not* asserted. Logged effective GPU time ≈6.75 h.
- **HD95 normalisation is a documented proxy**, not the competition's official formula
  (which is not published in the dataset README). Raw HD95 in mm is reported alongside it.
- **Lesion-sensitivity ceiling.** With GT WT averaging 3.36 components (max 21), full
  sensitivity is unreachable without paying the FP penalty; this bounds the achievable total
  at roughly 74–75 under this rubric.
- **No clinical claim.** Robustness evidence is preliminary (8 held-out cases, synthetic
  corruptions, Dice only) and is not offered as a clinical-validation result.
- **ET absence is under-represented** (20/457 train cases), which sharpens the penalty on the
  minority of ET zero-Dice cases.
