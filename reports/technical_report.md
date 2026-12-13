# Pixels to Prognosis — Round 2: 3D Glioma Segmentation
## Technical Report

**Task.** Segment four multimodal MRI channels (T1-native, T1-contrast, T2-weighted,
T2-FLAIR) into three nested glioma sub-regions — whole tumour (WT = labels 1∪2∪3),
tumour core (TC = 1∪3) and enhancing tumour (ET = 3) — plus background (0).

**Scale.** 457 training cases with voxel-level labels, 115 hidden test cases, on a
common 240×240×155, 1 mm isotropic grid.

**Hard constraints honoured.** No pretrained weights (every parameter is
randomly initialised), no external data, predictions for all 115 test IDs, and
outputs that preserve the original NIfTI dimensions, orientation and affine with
integer labels 0–3.

**Compute-budget caveat (corrected).** The **9 T4-GPU-hour budget is marked
*needs verification*, not claimed.** The final 38-epoch training ran on a 4 GB
**RTX 3050 Laptop GPU**, not a T4 (see §5); no defensible conversion to T4-hours
exists from the available logs.

---

### 1. Dataset verification (Phase 1)

A forensic pass over every case produced `dataset_inventory.csv`,
`patient_quality_report.csv`, `label_distribution.csv` and `dataset_summary.json`.
Key findings:

| Check | Result |
|---|---|
| Train manifest vs. disk | 457 / 457, no duplicates, no missing |
| Test IDs | 115, no overlap with train |
| Shape consistency | 457/457 = 240×240×155, consistent within case |
| Affine consistency | consistent within every case |
| Orientation | LPS, 100% |
| NaN / Inf | 0 cases |
| Empty modalities | 0 |
| Invalid labels | 0 (only {0,1,2,3}) |
| Cases without ET | 20 |
| Cases without necrotic core | 26 |
| Mean ET volume | 21,374 mm³ (median 16,658 mm³) |
| Mean WT volume | 94,866 mm³ |
| Mean background fraction | 98.94 % |

**Data-layout quirk.** 101/457 train and 16/115 test cases store each volume not
as a plain `.nii/.nii.gz` file but as a *directory* whose name ends in
`.nii`, containing the real volume one level down (e.g.
`R2-0001_t1n.nii/00000430_brain_t1.nii`). The manifest also advertises `.nii.gz`
while the actual extension is `.nii`. A transparent resolver
([utils.py](../src/utils.py) `_find`) handles both. This was the single largest
blocker and is documented so reproduction does not silently fail.

---

### 2. Preprocessing (Phase 2)

Volumes are already co-registered, skull-stripped and on a common grid, so **no
resampling** is performed (avoiding interpolation-induced label damage).

1. **Robust intensity clipping** to the 0.5–99.5 percentile of non-zero voxels.
2. **Non-zero-region z-score** normalisation per modality; background (== 0) is
   kept exactly at 0 so it remains semantically "outside brain".
3. **Brain bounding-box crop** over the union of modalities (4-voxel margin),
   removing ~85 % empty space.
4. **Crop/pad to patch size** with an exactly invertible offset record so
   predictions map back to the original grid.

A float16 `.npz` cache of the normalised+cropped volumes (572/572 built, 0
errors) makes iteration over the ~46 GB dataset feasible.

---

### 3. Model architecture (Phase 4)

A from-scratch **3D U-Net**: 4 input channels → 4 output logits, encoder depth 4,
base width 24 (≈12.7 M parameters). Each stage is a double 3×3×3 convolution,
instance normalisation and LeakyReLU; the decoder uses transposed-convolution
upsampling with skip connections. Residual, attention-gated and lightweight
variants are selectable
through `model.arch` ([model.py](../src/model.py)). The width/depth were chosen
from the pilot below to fit a 4 GB GPU.

---

### 4. Loss and optimisation (Phase 5)

- **Loss**: soft Dice (foreground classes only) + class-weighted cross-entropy,
  class weights `[0.2, 1.0, 1.0, 2.0]` — background down-weighted, **ET
  up-weighted** because ET carries the largest score weight and is the
  tie-breaker. Generalized-Dice and focal variants are also implemented.
- **Optimiser**: AdamW, lr 3e-4, cosine schedule with 3-epoch warmup, weight
  decay 1e-5.
- **Stability**: mixed precision (AMP), gradient accumulation (effective batch
  8), gradient clipping at 1.0, early stopping (patience 12).
- **Early-stopping metric (corrected).** The *intended* monitor was validation ET
  Dice, but during the actual run the config key `val_dice_et` did not match the
  key the trainer emits, `val_dice_ET`, so the `metrics.get(monitor, default)`
  fallback silently selected the checkpoint by **validation mean Dice**. Both
  **mean Dice and ET Dice peaked at the same epoch (26)**, so the shipped
  checkpoint is unchanged either way; the config has since been corrected to
  `val_dice_ET`. The selection metric for the shipped model was **mean Dice**.
- **Augmentation** (anatomy-preserving only): per-axis flips, in-plane 90°
  rotations, intensity scale/shift, gamma, mild Gaussian noise and small affine
  jitter. Aggressive warps that destroy anatomy are deliberately excluded.
- **Sampling**: foreground/ET-biased patch sampling (70 % of patches centred on
  tumour / enhancing voxels) to counter ~99 % background.

---

### 5. Compute budget and training record (Phase 6)

The competition allows **9 T4-GPU-hours**. The final training **did not run on a
T4** — it ran on an NVIDIA **RTX 3050 Laptop GPU (4.29 GB VRAM, 15.8 GB RAM)**.
Pilot sweeps measured 96³/b2/base16 = 1.18 GB, 128³/b2/base16 = 2.68 GB and
128³/b1/base24 = 2.09 GB peak VRAM. The selected configuration — **128³ patches,
base 24, batch 1, grad-accum 8, AMP** — trains inside 4 GB and scales to a larger
batch on a 16 GB T4.

**Training record (from `logs/training.csv`, 38 logged epochs):**

| Item | Value |
|---|---|
| GPU | RTX 3050 Laptop GPU |
| VRAM | 4.29 GB |
| Epochs run | 38 (early stop; 40 allowed) |
| Wall time (Σ epoch time) | ≈ **5.84 h** |
| Documented sleep gaps | epoch 7 ≈ 2.33 h, epoch 29 ≈ 0.43 h (machine sleep) |
| Effective compute (gaps removed) | ≈ **3.25 h** |

Because the hardware was a 3050, not a T4, **9 T4-GPU-hour compliance is
*needs verification*** — it is not derived or claimed. The record above is logged,
not estimated; no conversion to T4-hours is asserted.

A patient-level **stratified split** (80/20 → 365 train / 92 validation),
stratified by WT-volume quartile × ET presence, guarantees no patient leakage
([make_splits.py](../src/make_splits.py)).

---

### 6. Validation results (Phase 7)

Metrics are computed per patient over the held-out split and reported with mean,
median and standard deviation (`dice_results.csv`, `hd95_results.csv`,
`lesion_sensitivity.csv`, `false_positive_analysis.csv`,
`validation_summary.csv`). The empty-region policy specified in the competition
instructions is used (both empty → 1, one empty → 0). HD95 is the medpy/BraTS
convention in **physical millimetres**. A separate 0–1 normalised HD figure is
reported as a **non-official proxy** only (see §10) — never as the official score.
**The competition's exact HD95 normalisation formula is not published in the
provided dataset README and is therefore marked *needs verification*.**

**Held-out split, n = 92 patients** (checkpoint = epoch 26, selected on validation
**mean Dice**; mean Dice and ET Dice both peaked at epoch 26; no test-time
augmentation).

| Metric | WT | TC | ET | Mean |
|---|---|---|---|---|
| Dice (mean) | **0.891** | **0.839** | **0.791** | **0.840** |
| Dice (median) | 0.921 | 0.929 | 0.888 | 0.908 |
| Dice (std) | 0.088 | 0.222 | 0.246 | 0.157 |
| HD95 (mm, mean) | 10.45 | 6.06 | 5.71 | — |
| HD proxy 0–1 (**non-official**, see §10) | 0.829 | 0.867 | 0.857 | — |
| Lesion sensitivity (mean) | 0.745 | 0.820 | 0.750 | — |
| False-positive volume (mean, mm³) | 1232 | — | 421 | — |

Interpretation: median Dice is markedly higher than the mean (e.g. ET 0.888 vs
0.791), showing that most patients segment very well and the mean is dragged down
by a minority of hard cases — typically those with no enhancing tumour (20 of 457
training cases), which the one-empty→0 policy scores harshly. Whole-tumour is the
most stable region; ET is the most variable, consistent with its small, thin,
ring-like structure.

---

### 7. Inference and post-processing (Phase 9)

Sliding-window inference (128³ window, 50 % overlap, Gaussian weighting) under
AMP. Post-processing is deliberately conservative — lesion-wise sensitivity is
scored, so small true lesions must not be discarded:

- anatomical hierarchy enforcement (edema inside core → core; ET ⊆ TC ⊆ WT);
- optional, **ET-protected** small-component removal.

Predictions are restored to the original 240×240×155 grid and affine and written
as `uint8` NIfTI. All 115 test masks are packaged at the archive root as
`predictions.zip`, then verified programmatically
([verify_submission.py](../src/verify_submission.py)):

- 115 / 115 expected IDs present, 0 missing, 0 malformed;
- every mask matches the reference shape and affine;
- label values observed across the whole submission ⊆ {0, 1, 2, 3};
- the zip archive contains exactly 115 entries, one per test ID.

Result: **VALID SUBMISSION.** Inference throughput was 1.94 s/case (115 cases in
223 s) on the 4 GB development GPU.

---

### 8. Robustness and quality control (Phase 10)

[quality_control.py](../src/quality_control.py) provides an input gate
(structural + intensity-outlier checks, returning *"Input quality insufficient -
expert review required."* when inputs are unusable), an output check
(anatomical consistency, confidence, implausible volume) and corruption
simulations (missing modality, noise, intensity shift, mis-registration) used to
characterise degradation.

**Input gate over all 572 cases:** 571 pass cleanly; 1 case (R2-0009) is flagged
`warn` for intensity outliers across all four modalities (a different acquisition
profile). No case fails.

**Robustness (mean Dice over 8 held-out patients, `robustness_results.csv`):**

| Corruption | WT | TC | ET | Mean |
|---|---|---|---|---|
| Clean | 0.879 | 0.914 | 0.876 | 0.890 |
| Gaussian noise (σ = 0.3) | 0.865 | 0.907 | 0.869 | 0.881 |
| Intensity shift (×1.3, +0.2) | 0.879 | 0.914 | 0.876 | 0.890 |
| Mis-registration (3-voxel shift) | 0.872 | 0.907 | 0.870 | 0.883 |
| Missing modality (T2-FLAIR zeroed) | 0.671 | 0.802 | 0.776 | 0.750 |

**Scope and limitations of this robustness test (accurate description):** this is
**preliminary evidence only**, not a clinical-robustness claim:

- **Eight** validation cases (the first 8 of the split, which lie *inside* the
  early-stopping monitoring subset) — no independent test, no confidence intervals.
- Perturbations are **synthetic** and applied to the **already-normalised** tensors;
  the noise variant uses a single random draw (no repetition).
- Only **Dice** is measured (no HD95, no lesion-wise sensitivity).
- "Clean" here is the 8-case mean (0.890), **not** the 92-case headline (0.840).

Within that scope the model degrades smoothly under noise, intensity shift and
small mis-alignment — consistent with the non-zero z-score normalisation and
intensity augmentation — and degrades more sharply, but not catastrophically,
when one modality is entirely absent.

---

### 9. Reproducibility and repository layout

```
configs/config.yaml          single source of truth (seed = 42)
src/  utils · data_validation · preprocessing · make_splits · model · losses
      augmentations · dataset · train · metrics · validate · postprocessing
      inference · quality_control · build_cache
notebooks/kaggle_glioma_segmentation.ipynb
checkpoints/  logs/  predictions/  visualizations/  reports/
```

Deterministic seeding, CSV experiment logs and serialized checkpoints
(`best_model.pt`, `last.pt`) allow exact reproduction. No run overwrites the
original data.

### 10. Limitations

- HD95 normalisation and the exact anatomical-consistency rubric are published
  only on the competition evaluation page; we report physics-meaningful HD95 (mm)
  and a clearly-flagged 0–1 proxy, **never** as the official number. The official
  formula here is **needs verification**.
- **Final training ran on a 4 GB RTX 3050 Laptop GPU (not a T4)**; the logged wall
  time was ≈5.84 h (≈3.25 h effective after two machine-sleep gaps). **9
  T4-GPU-hour compliance is unverified** and is not claimed.
- The robustness study is small (n=8) and synthetic — see §8 — and does not
  establish clinical robustness.
- 20 training cases have no enhancing tumour, which penalises ET metrics under
  the one-empty→0 policy; expected scores account for this.
- The checkpoint was selected by **validation mean Dice** (monitor-key fallback),
  though mean and ET Dice both peaked at epoch 26 — see §4.
