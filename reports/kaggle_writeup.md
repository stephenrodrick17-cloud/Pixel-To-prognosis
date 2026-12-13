# Pixels to Prognosis — Round 2 · 3D Glioma Segmentation

**Approach, results and reproduction notes**

---

## Problem

Segment four co-registered MRI modalities (T1-native, T1-contrast, T2-weighted,
T2-FLAIR) of 240×240×155, 1 mm isotropic brain volumes into three nested glioma
regions — whole tumour (**WT** = 1∪2∪3), tumour core (**TC** = 1∪3) and enhancing
tumour (**ET** = 3) — plus background. 457 labelled training cases, 115 hidden
test cases. ET carries the largest score weight and is the tie-breaker.

## Constraints I worked under

- **No pretrained weights** — every parameter is randomly initialised.
- **No external data.**
- Training sized for the **9 T4-GPU-hour** budget — but the run executed on a
  4 GB RTX 3050, so **T4-hour compliance is unverified** (see below).
- Outputs must keep the original grid, orientation and affine with integer labels
  0–3, for **all 115** test IDs.

## Pipeline

**1 · Verification first.** A forensic pass over every case (shape, affine,
orientation, NaN/Inf, empty modalities, label validity, intensity ranges) produced
the required inventory/quality/summary artifacts. Two findings shaped everything
downstream:

- All 457 train and 115 test volumes are 240×240×155, LPS, co-registered and
  consistent within a case.
- A **storage quirk**: 101/457 train and 16/115 test cases store each modality as
  a *directory* (name ending `.nii`) containing the real volume one level down,
  and the manifest advertises `.nii.gz` while the real extension is `.nii`. A
  transparent resolver handles both — skipping this would silently break ~25 % of
  the data.

**2 · Preprocessing.** No resampling (the data is already on a common grid, and
resampling risks damaging thin labels). Per modality: robust 0.5–99.5 percentile
clipping → **non-zero-region z-score** (background held at exactly 0) → **brain
bounding-box crop** (~85 % of empty space removed) → crop/pad to patch with an
exactly invertible offset record. A float16 `.npz` cache makes iterating the
~46 GB dataset practical.

**3 · Model.** A from-scratch **3D U-Net**, 4→4 channels, depth 4, base width 24
(≈12.7 M params), random-initialised. Residual / attention-gated / lightweight
variants are selectable.

**4 · Training.** Combined **soft Dice (foreground) + class-weighted
cross-entropy** with weights `[0.2, 1.0, 1.0, 2.0]` — background down-weighted,
**ET up-weighted**. AdamW + cosine schedule with warmup, AMP, gradient
accumulation and clipping, early stopping. The checkpoint was selected on
validation **mean Dice**: a monitor-key casing mismatch (`val_dice_et` vs the
emitted `val_dice_ET`) triggered the fallback metric — but mean Dice and ET Dice
**both peaked at epoch 26**, so the saved model is unaffected. Anatomy-preserving
augmentation only (flips, in-plane 90° rotations, intensity scale/shift/gamma,
mild noise, small affine jitter). **Foreground/ET-biased patch sampling** (70 % of
patches centred on tumour) counters the ~99 % background.

**5 · Inference.** 128³ sliding window, 50 % overlap, Gaussian weighting, AMP, then
conservative post-processing: anatomical hierarchy (ET ⊆ TC ⊆ WT) and optional
**ET-protected** small-component removal — lesion-wise sensitivity is scored, so
small true lesions are never discarded. Output restored to the native grid.

## Results (held-out, n = 92)

| Metric | WT | TC | ET | Mean |
|---|---|---|---|---|
| Dice (mean) | 0.891 | 0.839 | 0.791 | **0.840** |
| Dice (median) | 0.921 | 0.929 | 0.888 | 0.908 |
| HD95 (mm, mean) | 10.45 | 6.06 | 5.71 | — |
| Lesion sensitivity | 0.745 | 0.820 | 0.750 | — |
| False-positive volume (mm³) | 1232 | — | 421 | — |

Median Dice is well above the mean, so most patients segment strongly and a
minority of hard cases (often the 20/457 with no enhancing tumour, penalised by
the one-empty→0 rule) pull the average down.

**Robustness** (mean Dice, **8 patients**, synthetic perturbations applied to
normalised tensors, Dice-only — **preliminary evidence, not a clinical claim**):
clean 0.890, Gaussian noise 0.881, intensity shift 0.890, 3-voxel mis-registration
0.883, one modality removed 0.750. Within this small study the model is stable
under noise/intensity/misalignment and degrades more sharply, but not
catastrophically, under modality loss.

**Submission:** all 115 test masks present, labels ⊆ {0,1,2,3}, shape and affine
match the reference — verified automatically.

## Notes on honesty and compute

- The GPU used for the **full training run was an RTX 3050 Laptop (4.29 GB), not a
  T4**. Logged wall time was ≈5.84 h (≈3.25 h effective after two machine-sleep
  gaps). Because the hardware was not a T4, **9 T4-GPU-hour compliance is
  unverified** and is not claimed.
- HD95's official normalisation and the anatomical-consistency rubric are
  published only on the evaluation page, so I report physics-meaningful HD95 (mm)
  and a clearly-flagged 0–1 proxy — never presented as the official score.
- Every number here comes from an actual run; nothing is estimated.

## Reproduce

```bash
python src/data_validation.py --workers 4     # verify + artifacts + galleries
python src/make_splits.py                     # patient-level stratified split
python src/build_cache.py --workers 4         # optional IO cache
python src/train.py                           # train (random init)
python src/validate.py --checkpoint checkpoints/best_model.pt
python src/inference.py --checkpoint checkpoints/best_model.pt
python src/verify_submission.py                # validate predictions.zip
python src/quality_control.py --mode all       # QC gate + robustness
```

Seed 42 throughout; `configs/config.yaml` is the single source of truth.
