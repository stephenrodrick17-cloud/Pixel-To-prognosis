# Pixels to Prognosis — Round 2: 3D Glioma Segmentation

**Biogen Shaastra, IIT Madras.** A reproducible, *from-scratch* 3D U-Net that segments
glioma sub-regions from four MRI modalities — trained with **no pretrained weights**
(every learnable parameter is randomly initialised) and **no external data**.

![Pixels to Prognosis — cover](visualizations/cover_image.png)

**Headline result: mean Dice 0.840** on a 92-patient held-out split
(WT 0.891 · TC 0.839 · ET 0.791) · **115 / 115** hidden test masks delivered ·
submission `VERIFY_SUBMISSION → VALID`.

---

## At a glance

| | |
|---|---|
| Task | 3D multimodal MRI glioma sub-region segmentation |
| Regions | WT = {1,2,3} · TC = {1,3} · ET = {3} (labels 0–3 only) |
| Input | T1n, T1c, T2w, FLAIR — 240×240×155, 1 mm isotropic, LPS |
| Data | 457 labelled / 115 hidden test cases (competition data only) |
| Model | 3D U-Net, 4→4 channels, base 24, depth 4, **≈12.7 M params**, random init |
| Training | AdamW · cosine + 3-epoch warmup · AMP · grad-accum 8 · 40 epochs · seed 42 |
| Headline | **mean Dice 0.840** · ET Dice **0.791** |
| Deliverable | `predictions/predictions.zip` — 115 masks, flat archive |

> **Competition rules honoured:** no external data · no pretrained weights · outputs keep
> the original NIfTI grid/orientation/affine with integer labels 0–3 · all 115 test IDs predicted.

---

## 1. What we built

![3D U-Net architecture](visualizations/architecture_diagram.png)

A from-scratch **3D U-Net** (`src/model.py`): a 4-channel stem, four encoder stages with
`Conv3d → InstanceNorm(affine) → LeakyReLU(0.01)` blocks, `MaxPool3d(2)` downsampling,
symmetric `ConvTranspose3d(2, stride=2)` decoder with skip connections, and a 1×1
convolution head producing 4-class logits. Base width 24, depth 4, dropout 0 — **12.70 M
parameters**, all randomly initialised (no `load_state_dict`, no pretrained backbone).

---

## 2. What we did — the end-to-end pipeline

![Dataset gallery — four modalities](visualizations/gallery_mri.png)

![Segmentation overlay](visualizations/gallery_overlay.png)

| Phase | Script | What it does |
|---|---|---|
| 1 · Inspect | `data_validation.py` | Forensic audit of every case → inventory/quality/label CSVs + galleries |
| 2 · Preprocess | `preprocessing.py` / `build_cache.py` | Non-zero-region z-score, 0.5/99.5 percentile clip, brain-bbox crop (margin 4), invertible pad/crop; optional float16 `.npz` cache |
| 3 · Split | `make_splits.py` | Patient-level stratified split (WT-volume quartile × ET presence), seed 42 → 365 train / 92 val |
| 4 · Model | `model.py` | From-scratch 3D U-Net (above) |
| 5 · Train | `train.py` | Foreground/ET-biased patch sampling, DiceCE loss, AdamW + cosine, AMP, grad-accum + clip, early stopping |
| 6 · Pilot | `train.py --pilot` | Measures VRAM & throughput before committing to a long run |
| 7 · Validate | `validate.py` | Patient-level sliding-window inference → Dice, HD95 (mm), lesion sensitivity, FP volume |
| 9 · Infer | `inference.py` | All 115 test cases → `predictions/raw/` + `predictions.zip` + overlay gallery |
| 9 · Gate | `verify_submission.py` | Independent validation of the **NIfTI files inside the ZIP**; non-zero exit on any failure |
| 10 · QC | `quality_control.py` | Input gate + synthetic robustness simulations |

**Dataset facts confirmed by Phase 1:** 457 train / 115 test, no id overlap; all volumes
240×240×155, 1 mm isotropic, LPS, co-registered and skull-stripped; 4 modalities per case;
labels only {0,1,2,3}; no NaN/Inf/empty volumes; **20/457 cases have no enhancing tumour**.
The loader transparently handles the competition's mixed file layout (`<case>_<mod>.nii`
file-or-folder) via `utils.resolve_case_files`.

---

## 3. What we achieved — results

Held-out split, **n = 92 patients**, checkpoint epoch 26, no test-time augmentation.
All numbers below come from **actual runs** (`logs/validate.log`, `dice_results.csv`,
`hd95_results.csv`, `lesion_sensitivity.csv`, `false_positive_analysis.csv`,
`validation_summary.csv`).

![Training curves](visualizations/training_curves.png)

![Validation curves](visualizations/validation_curves.png)

### 3.1 Per-region metrics (local run)

| Region | Dice (mean) | Dice (median) | HD95 mm (mean) | Lesion sensitivity |
|---|---|---|---|---|
| WT (whole tumour) | 0.891 | 0.921 | 10.45 | 0.745 |
| TC (tumour core) | 0.839 | 0.929 | 6.06 | 0.820 |
| ET (enhancing tumour) | 0.791 | 0.888 | 5.71 | 0.750 |
| **Mean** | **0.840** | 0.913 | — | — |

False-positive volume (predicted components touching no GT voxel): WT 1231.6 mm³ · ET 421.3 mm³.

![Validation overlays](visualizations/validation_overlays/val_overlays.png)

### 3.2 Two independent runs of the same pipeline

| Run | Hardware | Dice WT | Dice TC | Dice ET | Mean |
|---|---|---|---|---|---|
| Local — `best_model.pt` (repo) | RTX 3050 Laptop, 4.29 GB | 0.891 | 0.839 | 0.791 | **0.840** |
| Kaggle — T4-trained checkpoint | **Tesla T4, 15.6 GB** | 0.892 | 0.841 | 0.793 | **0.842** |

Both evaluated on the **same 92-patient split**, each with its own epoch-26 checkpoint and no
TTA. The ~0.002 Dice agreement across a different GPU, driver and PyTorch build confirms the
result is stable and reproducible.

### 3.3 Robustness (preliminary — *not* clinical robustness)

Mean Dice, 8 patients, synthetic perturbations on normalised tensors (Dice-only),
from `reports/robustness_results.csv`:

| Corruption | WT | TC | ET | Mean |
|---|---|---|---|---|
| Clean | 0.879 | 0.914 | 0.876 | 0.890 |
| Gaussian noise (σ=0.3) | 0.865 | 0.907 | 0.869 | 0.881 |
| Intensity shift (×1.3, +0.2) | 0.879 | 0.914 | 0.876 | 0.890 |
| Mis-registration (3-voxel) | 0.872 | 0.907 | 0.870 | 0.883 |
| Missing modality (FLAIR zeroed) | 0.671 | 0.802 | 0.776 | 0.750 |

### 3.4 Input quality gate

571 / 572 cases pass the Phase-10 input gate; one case (`R2-0009`) is flagged `warn`
(intensity outliers). No case fails (`reports/input_qc.csv`).

---

## 4. Final submission

![Test prediction gallery](visualizations/test_predictions/test_prediction_gallery.png)

`predictions/predictions.zip` contains **exactly 115 masks** (one per hidden test ID),
flattened at the archive root, each preserving the reference **240×240×155** grid and
affine with integer labels ⊆ {0,1,2,3} and a valid **ET ⊆ TC ⊆ WT** hierarchy.
`src/verify_submission.py` independently inspects the NIfTI files *inside* the archive and
reports **`VALID SUBMISSION`**.

---

## 5. Kaggle Tesla T4 execution

The notebook was also executed end-to-end on a **Kaggle Tesla T4**. Environment gate output:

```
PROJECT_ROOT : /kaggle/working/pixels-to-prognosis
free disk    : 20.9 GB   |  cache : DISABLED | need >= 4.0 GB
Disk gate PASSED - cache DISABLED
MONAI : 1.6.2   torch : 2.11.0+cu130   numpy : 2.1.3   CUDA : 13.0
GPU   : Tesla T4   VRAM : 15.64 GB
Environment gate PASSED.
```

Observed on the T4:

* **Phase 1** — 457/457 cases inspected, all 240×240×155 · LPS · no NaN/Inf.
* **Phase 3** — Train = 365, Val = 92 (seed 42).
* **Pilot** — peak VRAM **2.09 GB**, ≈0.28 s/optimiser step.
* **Training** — a fresh from-scratch run advanced **33 epochs in ≈5.3 h** (≈505–536 s/epoch)
  before the session was cut; validation Dice within that run peaked at **mean 0.892** (epoch 31).
* **Validation** — on the T4-trained epoch-26 checkpoint: Dice WT 0.8925 · TC 0.8406 · ET 0.7928;
  HD95 WT 10.58 · TC 7.03 · ET 6.59 mm.
* **Inference** — all **115** test cases predicted in **150 s** (1.31 s/case); the archive was
  re-verified on the T4 (`VALID SUBMISSION`).
* The fail-fast gate worked as designed: one validation attempt aborted immediately on a
  missing-modality error (unextended config paths) and was re-run successfully after the
  data root was corrected.

> **Provenance note.** The notebook's validation and inference used a **T4-trained** epoch-26
> checkpoint — its embedded config is rooted at `/kaggle/working/pixels-to-prognosis` with the
> cache disabled, saved mean Dice 0.8959. The checkpoint shipped in this repo
> (`checkpoints/best_model.pt`) is instead the **RTX 3050** run (config rooted at
> `d:/pixels-to-prognosis`, cache enabled, mean Dice 0.8937). These are two distinct models;
> both are reported in §3.2.

---

## 6. Compute & budget

| Run | Hardware | Epochs | Wall time |
|---|---|---|---|
| Local — `checkpoints/best_model.pt` (repo) | RTX 3050 Laptop, 4.29 GB VRAM | 38 / 40 | ≈5.84 h (≈3.25 h effective; two machine-sleep gaps) |
| Kaggle — T4-trained checkpoint | Tesla T4, 15.64 GB VRAM | 33 (session-cut) | ≈5.3 h |

Measured on the T4 at ≈505–536 s/epoch, a full 40-epoch run **extrapolates to ≈6.4 h** of
training (≈7 h including validation and inference) — inside the 9 h budget. Because the T4
run was **cut by the session limit before the full schedule completed**, this is an
extrapolation from measured per-epoch times, **not** a completed end-to-end measurement; the
official **9 T4-GPU-hour compliance therefore remains unconfirmed** and is not claimed.

`logs/compute_log.csv` records measured compute only (GPU model, VRAM, wall-clock, best
epoch). It contains **no T4 conversion estimates**.

---

## 7. Reproduce

```bash
pip install nibabel einops monai pyyaml tqdm pandas scipy scikit-learn matplotlib seaborn

python src/data_validation.py --workers 4        # Phase 1 → inventory/quality/label CSVs
python src/make_splits.py                        # Phase 3 → data/splits/train_val_split.json
python src/build_cache.py --workers 4            # one-time preprocessed cache (optional)
python src/train.py --pilot 6                    # Phase 6 VRAM/speed pilot
python src/train.py                              # Phase 5 training → checkpoints/best_model.pt
python src/validate.py --checkpoint checkpoints/best_model.pt --save-preds   # Phase 7
python src/inference.py --checkpoint checkpoints/best_model.pt               # Phase 9 → predictions.zip
python src/verify_submission.py                  # final gate (exit 0 == VALID)
```

Inference only:

```bash
python src/inference.py --checkpoint checkpoints/best_model.pt [--tta]
```

On Kaggle, `notebooks/kaggle_glioma_segmentation.ipynb` runs the whole pipeline
end-to-end with fail-fast gates (dependency, disk, and Tesla-T4 checks) before any
GPU work. Paths are re-rooted through `P2P_ROOT`, `P2P_DATA` and `P2P_CACHE`.

---

## 8. Repository layout

```
pixels-to-prognosis/
├── configs/config.yaml            # single source of truth (paths, model, training)
├── src/                           # pipeline: validation → preprocess → train → infer → verify
├── notebooks/kaggle_glioma_segmentation.ipynb   # end-to-end Kaggle notebook
├── checkpoints/best_model.pt      # epoch-26 checkpoint used for the submission
├── predictions/predictions.zip    # 115-mask submission archive
├── visualizations/                # figures used in this README
├── reports/                       # technical report (md + pdf) and Kaggle writeup
├── logs/                          # training/validation/inference/compute logs
└── data/splits/                   # patient-level split
```

---

## 9. Honesty & limitations

* **Compute:** training was performed on **two machines** — a 4.29 GB **RTX 3050 Laptop**
  (the repo's shipped `best_model.pt`, 38 epochs) and a **Kaggle Tesla T4** (a from-scratch
  run cut at epoch 33 by the session limit; the notebook's validated and inferred epoch-26
  checkpoint is T4-trained). Neither run completed the full 40-epoch schedule end-to-end, so
  the **9 T4-GPU-hour budget is not verified** and no T4-hour conversion is presented as fact.
* **Monitor-key bug (documented):** the trainer silently fell back from `val_dice_ET` to
  `val_mean_dice` for checkpoint selection because of a casing mismatch. Mean Dice and ET
  Dice both peaked at **epoch 26**, so the saved model is unaffected.
* **HD95:** the competition's exact normalisation is published only on its Evaluation page;
  physical **HD95 (mm)** is reported here. The 0–1 HD *proxy* in `src/metrics.py` is
  **non-official** and is never presented as the competition score.
* **Robustness** evidence is preliminary (n = 8, synthetic) — see §3.3.
