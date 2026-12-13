# FINAL SUBMISSION READINESS — Pixels to Prognosis Round 2

**Prepared after:** the independent Round 2 audit (`FINAL_AUDIT_REPORT.md`) and the
correction/preparation pass below.
**Model handling:** `best_model.pt` / `last.pt` were **not** modified or retrained;
all predictions and original training results are preserved.
**Nothing was uploaded to Kaggle.**

Verdict vocabulary: `PASS` (verified) · `FAIL` (verified defective) ·
`NEEDS VERIFICATION` (cannot be confirmed from available artifacts).

---

## A. Official competition requirements

Sources checked: `participants/README.md` (dataset), the competition master
instruction file, `train_manifest.csv`, `test_case_ids.csv`.

| Requirement | Source of truth | Status | Notes |
|---|---|---|---|
| Region definitions WT=1∪2∪3, TC=1∪3, ET=3 | dataset README + instructions | **PASS** | Implemented in `src/metrics.py` |
| Empty-region handling (both empty → Dice 1 / HD 1; one empty → Dice 0 / HD 0) | master instructions §10 | **PASS** | Implemented; "official" page not separately accessible → policy itself matches the stated rule |
| **Official HD95 normalisation formula** | competition *Evaluation page* (not in the dataset README) | **NEEDS VERIFICATION** | Formula not published in any artifact we hold. We report physical HD95 (mm) + a **non-official** proxy. Not invented. |
| Scoring weights (WT 20 / TC 20 / ET 25 / anatomy+FP 20; report 15; ET tie-breaker) | master instructions §3 | **PASS** (recorded) | Drives ET emphasis |
| T4 GPU-hour restriction = 9 T4-hours | master instructions §2, §9 | **NEEDS VERIFICATION** (compliance) | Rule recorded; the run used an RTX 3050, so compliance is not proven (see §D) |
| No pretrained weights / no external data | master instructions §2 | **PASS** | 0 grep hits for pretrained/hub/external; only local checkpoint loads |
| Submission format `<case_id>.nii.gz`, 115 files, root-level, int labels 0–3, preserve affine | dataset README + instructions §12 | **PASS** | Verified (§E) |
| Kaggle writeup ≤ 2,000 words | master instructions §15 | **PASS** | 832 words |
| Technical report PDF | master instructions §14–15 | **PASS** | `reports/technical_report.pdf` (≈1,911-word source) |
| Public notebook (full pipeline) | master instructions §16C | **PASS** | `notebooks/kaggle_glioma_segmentation.ipynb` |

---

## B. Technical-documentation corrections (applied)

| Correction | Files updated | Status |
|---|---|---|
| Early stopping: state that the run selected the checkpoint by **validation mean Dice** (monitor-key casing fallback), not ET Dice | `reports/technical_report.md` §4, `reports/kaggle_writeup.md`, `README.md` §7 | **PASS** |
| State that **mean Dice and ET Dice both peaked at epoch 26** (artifact unaffected) | same three docs | **PASS** |
| Distinguish physical **HD95 (mm)** from the **non-official 0–1 proxy**; never present the proxy as official | `technical_report.md` §6/§10, `kaggle_writeup.md`, `README.md` §8 | **PASS** |
| Document **RTX 3050 Laptop** training; mark **9 T4-hour compliance unverified** | `technical_report.md` §0/§5/§10, `kaggle_writeup.md`, `README.md` §3/§8 | **PASS** |
| Robustness described accurately: **8 validation cases, synthetic perturbations, preliminary only** | `technical_report.md` §8, `kaggle_writeup.md`, `README.md` §7 | **PASS** |
| Architecture description fixed (InstanceNorm + LeakyReLU, not batch-norm/ReLU) | `technical_report.md` §3 | **PASS** |
| PDF regenerated from the corrected report | `reports/technical_report.pdf` | **PASS** |

---

## C. Deliverable verification (all exist and open)

| # | Deliverable | Path | Status |
|---|---|---|---|
| 1 | Best checkpoint | `checkpoints/best_model.pt` | **PASS** (50,843,957 B) |
| 1 | Last checkpoint | `checkpoints/last.pt` | **PASS** (50,836,369 B) |
| 2 | Python source | `src/` (16 modules) | **PASS** |
| 3 | Kaggle notebook | `notebooks/kaggle_glioma_segmentation.ipynb` | **PASS** (valid JSON, 18 cells) |
| 4 | Training CSV | `logs/training.csv` | **PASS** (38 rows) |
| 5 | Validation CSV | `logs/validation.csv` (+ `validation_summary.csv`) | **PASS** |
| 6 | Config + seed | `configs/config.yaml` (seed 42) | **PASS** |
| 7 | Compute log | `logs/compute_log.csv` | **PASS** (training record added, §D) |
| 8 | Prediction ZIP | `predictions/predictions.zip` | **PASS** (verified, §E) |
| 9 | Technical report PDF | `reports/technical_report.pdf` | **PASS** (14,872 B) |
| 10 | Kaggle writeup (<2,000 w) | `reports/kaggle_writeup.md` | **PASS** (832 words) |
| 11 | Architecture diagram | `visualizations/architecture_diagram.png` | **PASS** |
| 12 | Training curves | `visualizations/training_curves.png` | **PASS** |
| 12 | Validation curves | `visualizations/validation_curves.png` | **PASS** |
| 13 | GitHub README | `README.md` | **PASS** |
| — | Metrics (support) | `dice_results.csv`, `hd95_results.csv`, `lesion_sensitivity.csv`, `false_positive_analysis.csv`, `validation_summary.csv` | **PASS** |
| — | Robustness / QC | `reports/robustness_results.csv`, `reports/input_qc.csv` | **PASS** |

Absolute root: `d:\pixels-to-prognosis\`.

---

## D. Compute log

Added to `logs/compute_log.csv` (measured values, no conversion):

```
training,38,21006.2,wall_h=5.84,effective_h=3.25,gpu=RTX 3050 Laptop,
vram_gb=4.29,ram_gb=15.8,epochs_allowed=40,best_epoch=26,
ckpt_metric=val_mean_dice,seed=42,sleep_gaps=epoch7+epoch29,
note=NOT_a_T4__9_T4h_budget_unverified
```

| Item | Value | Status |
|---|---|---|
| GPU | RTX 3050 Laptop | **PASS** |
| VRAM | 4.29 GB | **PASS** |
| Wall time | ≈5.84 h | **PASS** |
| Effective compute (sleep gaps removed) | ≈3.25 h | **PASS** |
| 9 T4-GPU-hour compliance | not converted / not claimed | **NEEDS VERIFICATION** |

---

## E. Final quality control

Re-ran the independent submission checks after all edits:

| Check | Result | Status |
|---|---|---|
| `src/verify_submission.py` | 115 expected, 115 on disk, 0 missing, 0 malformed, 115 zip entries → **VALID SUBMISSION** | **PASS** |
| Test case count | 115 | **PASS** |
| Case IDs match `test_case_ids.csv` | exact set match (0 missing, 0 extra) | **PASS** |
| NIfTI readable | 115/115 | **PASS** |
| Shape | all `(240, 240, 155)` | **PASS** |
| Affine vs reference `t1n` | 115/115 match | **PASS** |
| Integer labels, allowed set | `{0,1,2,3}` only | **PASS** |
| ZIP hygiene | 115 files, no subfolders, no duplicates, all `.nii.gz` | **PASS** |
| PDF vs writeup consistency | both state: mean-Dice selection, ep-26 both peaks, HD95 vs non-official proxy, RTX 3050 + unverified T4, n=8 synthetic robustness | **PASS** |

---

## F. Remaining risks

| Risk | Severity | Mitigation |
|---|---|---|
| 9 T4-GPU-hour compliance unproven (trained on RTX 3050) | Low–Medium | Total effective compute ≈3.25 h on a weak GPU ⇒ almost certainly under 9 T4-hours; flagged everywhere, not claimed. |
| Official normalised-HD95 formula unavailable | Medium | Report physical HD95 (mm) + clearly-labelled non-official proxy. Obtain the Evaluation-page formula before quoting an official HD number. |
| Robustness only n=8, synthetic | Low | Labelled "preliminary"; does not affect the submission artifact. |
| `hdscore_*` columns could be misread as official | Low | Labelled non-official in report/README; consider renaming. |
| Test-set FP / lesion behaviour unknown (hidden GT) | Low | Expected; not measurable pre-scoring. |
| Repo layout differs slightly from the prompt's suggested tree (notebook filename; `visualizations/*_curves.png` vs `visualizations/training_curves/`) | Low | Functionally equivalent; cosmetic. |

---

## G. Final recommendation

**READY TO SUBMIT.**

- The core submission artifact — `predictions/predictions.zip` — is **valid and
  independently verified** (115/115 IDs, correct shape/affine/labels, no
  duplicates/subfolders).
- All required documentation, figures and logs exist, open correctly, and are now
  **internally consistent**.
- No blocking `FAIL` items remain. The two open `NEEDS VERIFICATION` items
  (T4-hour compliance, official HD95 formula) do **not** block submission: the
  first is almost certainly satisfied and is disclosed, and the second is
  unavailable to anyone without the competition Evaluation page.

**Conditions / before pressing submit:**
1. Confirm the Kaggle writeup is entered under the correct track
   (*Round 2: Glioma Segmentation*) and add the required cover image to the media
   gallery.
2. If an official HD95 figure is mandatory, supply the Evaluation-page formula and
   re-run `src/validate.py` — do not substitute the proxy.
3. Upload only permitted code, weights, logs and documentation — **never the
   original competition data**.

*No competition data was published; no checkpoint was changed; no results were
fabricated; nothing was uploaded without explicit approval.*

---

# Kaggle submission preparation (pass D)

Scope: prepare the project for the actual Kaggle submission. The checkpoint was
**not** retrained or modified; predictions/training results are preserved;
nothing was uploaded.

## H. Kaggle notebook portability — blocker found, fixed, verified

| Finding | Detail | Status |
|---|---|---|
| **Blocker:** `config.yaml` stored the author's absolute Windows paths, and the notebook's `P2P_ROOT`/`P2P_DATA` variables never reached the scripts | every `!python {SRC}/…` step would have read `d:/pixels-to-prognosis/…` and failed on Kaggle | **FAIL → FIXED** |
| Fix 1 — `src/utils.py` | `load_config()` now re-roots every path from `P2P_ROOT` / `P2P_DATA` (new helper `_apply_env_overrides`). With no env var set the config is returned **unchanged**, so local runs are unaffected. | **PASS** |
| Fix 2 — notebook cell 1 | sets `P2P_ROOT`/`P2P_DATA`, auto-detects the mounted competition dataset under `/kaggle/input/*` (a dir containing `train_manifest.csv` or `train/`), and `os.chdir(PROJECT_ROOT)` so the relative `--config`/`--checkpoint` args resolve. | **PASS** |
| Fix 3 — notebook markdown cell 10 | "early stopping on ET Dice" → "validation Dice (ET-biased monitor; mean Dice tracked alongside)" to match the corrected docs. | **PASS** |
| Fix 4 — notebook cell ids | missing `id` fields populated; `nbformat.validate` now passes with no warning. | **PASS** |

Verification performed:
- Re-root simulation: with `P2P_ROOT=/kaggle/working/pixels-to-prognosis`,
  `P2P_DATA=…/participants` **all** config paths (train/test dirs, manifests,
  checkpoints, logs, predictions, visualizations, reports, inference output) are
  redirected under `/kaggle/working/…`; with no env vars the paths are unchanged.
- Notebook is `nbformat`-valid (18 cells).
- Per your decision, `RUN_TRAINING = True` is kept as the notebook default: on
  Kaggle it retrains from scratch on the T4 (a fresh copy — the shipped
  `checkpoints/best_model.pt` is **never** overwritten), which is what makes a
  log-verifiable ~9 T4-hour claim possible. Set it to `False` to reuse the
  shipped checkpoint instead.

**Honest limitation:** this was verified structurally (static + path-simulation),
**not** executed on a real Kaggle T4. Executing it there is outside this
environment. On Kaggle it needs: a **GPU accelerator enabled**, **monai**
preinstalled (Kaggle base image ships it — used only for
`sliding_window_inference`), and the **competition dataset added as an input**.
→ "Notebook runs end-to-end on Kaggle" = **NEEDS VERIFICATION (environment)**.

## I. Notebook produces the 115-case ZIP

`cell 15` runs `src/inference.py` → writes `predictions/raw/<case_id>.nii.gz`
and `predictions/predictions.zip`; `cell 17` re-checks the result inline.

Independently verified here (current artifacts): `predictions/predictions.zip`
= **115 entries, 0 missing, 0 corrupt, all at archive root, all `.nii.gz`,
3,660,436 B** → **SUBMISSION VALID**.

## J. No external data / no pretrained weights

**PASS.** Grep of `src/` found no `pretrained` / `from_pretrained` / `torchvision`
/ `timm` / `torch.hub` / `download` / `urlretrieve` / weight URLs. The only
non-stdlib model helper is `monai.inferers.sliding_window_inference` (a
published inference utility, not a weight). `load_state_dict` is used only to
load **our own** `best_model.pt`. All parameters are randomly initialised.

## K. Final upload checklist — exact filenames → destinations

| # | Artefact (exact path) | Kaggle destination | Notes |
|---|---|---|---|
| 1 | `predictions/predictions.zip` | **Competition → Submit Prediction** | The scored submission. |
| 2 | `notebooks/kaggle_glioma_segmentation.ipynb` | **Code → New Notebook** (public, §16C) | Import; set Accelerator = **GPU T4**; *Add Input → Competitions → Pixels to Prognosis R2*. |
| 3 | `reports/kaggle_writeup.md` | **Competition → Writeups** | Track = **Round 2: Glioma Segmentation**. |
| 4 | `visualizations/cover_image.png` | Writeup **Media Gallery** (required cover, §16B) | Newly generated from real overlays + architecture (1600×900). |
| 5 | `visualizations/architecture_diagram.png` | Media Gallery | §16B |
| 6 | `visualizations/training_curves.png` | Media Gallery | §16B |
| 7 | `visualizations/validation_curves.png` | Media Gallery | §16B |
| 8 | `visualizations/test_predictions/test_prediction_gallery.png` | Media Gallery (prediction overlays) | §16B |
| 9 | `visualizations/gallery_overlay.png` | Media Gallery (optional extra overlay) | §15 figure 4 |
| 10 | `checkpoints/best_model.pt` | **Kaggle Dataset** (§16D) | Final weights. |
| 11 | `logs/training.csv`, `logs/validation.csv`, `logs/compute_log.csv` | Kaggle Dataset (§16D) | Training / validation / compute logs. |
| 12 | `configs/config.yaml` | Kaggle Dataset (§16D) | Reproducible configuration. |
| 13 | `predictions/predictions.zip` | Kaggle Dataset (§16D) | Model outputs. |
| 14 | `reports/technical_report.pdf` (+ `.md`) | Kaggle Dataset / GitHub | Technical report. |
| 15 | `src/` (16 modules), `README.md`, `configs/`, `notebooks/` | **Public GitHub repo** (§16E) | Source + README + reproduction/inference instructions. |
| 16 | `requirements.txt` | GitHub repo (§16E) | Newly created — dependency manifest (§16E). |

**Never** upload the original competition data (`participants/`) to any public
resource (§16 IMPORTANT).

## L. Cover-image & writeup requirements (§16A/B)

| Requirement | Where | Status |
|---|---|---|
| Writeup ≤ 2,000 words | §15/§16A | **PASS** — `kaggle_writeup.md` = 832 words |
| Title, subtitle, methodology, validation results, compute report | §16A | **PASS** — all present in `kaggle_writeup.md` |
| Correct track "Round 2: Glioma Segmentation" | §16A | **PASS** (select on upload) |
| **Media gallery cover image** | §16B | **PASS** — `visualizations/cover_image.png` (1600×900) |
| Architecture diagram / training curves / prediction overlays in gallery | §16B | **PASS** — assets exist (rows 5–8 above) |

The required *cover image* was generated from genuine project visuals: the real
test-prediction overlay gallery (`test_predictions/test_prediction_gallery.png`)
as the hero panel, the 3D U-Net architecture diagram as an inset, and the actual
held-out metrics (WT 0.891 / TC 0.839 / ET 0.791, mean 0.840; 115/115 masks) in
the strap-line. Output: `visualizations/cover_image.png` (1600×900, landscape).

## M. Remaining compliance concerns

| Concern | Status | Detail |
|---|---|---|
| **9 T4-GPU-hour restriction** | **NEEDS VERIFICATION** | Training ran on an **RTX 3050 Laptop (4.29 GB)**, not a T4: ≈5.84 h wall / ≈3.25 h effective (38 epochs). Per master prompt §9 — *"Do not claim that a model was trained within the budget unless the logs verify it"* — compliance is **not claimed** anywhere. Total effective compute on a weak GPU makes 9 T4-hours very likely satisfied, but it is **not log-verifiable**. A log-verifiable claim would require one training run on Kaggle T4 within the budget (the notebook supports this; it would train a fresh copy — never the shipped checkpoint). |
| Official normalised-HD95 formula | **NEEDS VERIFICATION** | Not published in any artifact held; report states physical HD95 (mm) + a clearly-labelled non-official proxy. |
| `requirements.txt` (dependencies, §16E) | **PASS** | Created at the repo root (`requirements.txt`): torch, numpy, scipy, nibabel, scikit-learn, pandas, matplotlib, seaborn, monai, pyyaml, einops, tqdm. |
| Cover image (§16B) | **PASS** | `visualizations/cover_image.png` (1600×900), built from the real test-prediction gallery + architecture diagram. |
| Kaggle end-to-end execution | **NEEDS VERIFICATION (environment)** | Structurally fixed and simulated; not run on a real Kaggle T4 here. |

**Overall: artefacts are READY to upload.** No `FAIL` blocks the scored
submission; the scored artifact (`predictions/predictions.zip`) is valid. The
only remaining human action is selecting the correct track on upload
(*Round 2: Glioma Segmentation*) and, if a log-verifiable compute claim is
wanted, running the notebook once on a Kaggle T4. Nothing will be uploaded
without your explicit approval.

---

# Kaggle-readiness check before execution (pass E)

Non-destructive check of the 8 pre-execution questions. **The notebook was NOT
run** (that would retrain); everything below is static verification + the two
non-destructive fixes that the check required. No checkpoint was touched, nothing
was uploaded.

| # | Check | Verdict | Detail |
|---|---|---|---|
| 1 | Project available at `/kaggle/working/pixels-to-prognosis` | **BLOCKER → FIXED** | Cell 1 only *assumed* the path existed. Kaggle inputs mount **read-only** under `/kaggle/input` and are **not** copied into `/kaggle/working`. Cell 1 now locates the repo (dir containing `src/` + `configs/config.yaml`) under `/kaggle/input`, `shutil.copytree`s a writable working copy to `/kaggle/working/pixels-to-prognosis` (skipping `participants/`, `cache/`, `.git/`, `__pycache__/`), and raises a clear `FileNotFoundError` if no repo input is present. It also refuses to run if `PROJECT_ROOT` is under `/kaggle/input`. |
| 2 | Competition data detected; `P2P_DATA` → dir with `train/`, `test_inputs/`, `train_manifest.csv`, `test_case_ids.csv` | **FIXED** | Detection widened to scan `/kaggle/input/*` **and** `/kaggle/input/*/*` for a dir containing `train_manifest.csv` (or both `train/` and `test_inputs/`). Cell 1 now prints an explicit `True/False` line for each of the four expected items so any mismatch is visible immediately. |
| 3 | Commands use correct root / config / checkpoint / output paths | **PASS** | `{SRC}` is absolute; `--config configs/config.yaml` and `--checkpoint checkpoints/best_model.pt` are relative and resolve after `os.chdir(PROJECT_ROOT)`; inference writes to the re-rooted `PROJECT_ROOT/predictions/raw` and `predictions.zip`. |
| 4 | `RUN_TRAINING=True` trains fresh; local checkpoint untouched | **PASS** | The trainer writes only under `PROJECT_ROOT/checkpoints` (the writable working copy). Your local `best_model.pt` is never opened for write — at most the *Kaggle copy* is overwritten by the fresh run. |
| 5 | Dependencies available on Kaggle; no blind reinstall | **PASS** | Notebook contains **no** `pip` / `conda` / `install` / `download` / `curl` / `wget` / `git clone` (grep clean). torch, monai, nibabel, numpy, scipy, pandas, scikit-learn, matplotlib, seaborn, einops, tqdm, pyyaml all ship with the Kaggle image. **PyTorch is never reinstalled or downgraded.** (Notebook `language_info` version is informational only and does not affect execution.) |
| 6 | `predictions/predictions.zip` = exactly 115 predictions | **PASS** | `inference.py` does sliding-window inference over every id in `test_case_ids.csv` (115) then zips `predictions/raw/*.nii.gz` at the archive root. Already verified: 115 entries, 0 missing, 0 corrupt. |
| 7 | Compute logging records GPU model + training duration | **BLOCKER → FIXED** | `train.py` previously logged the GPU name to the console only and never wrote a `compute_log.csv` training row (the existing row was added by hand). It now appends `training,<epochs>,<wall_s>,gpu=…,epochs_run=…,epochs_allowed=…,best_<monitor>=…@ep…,peak_vram_gb=…,amp=…,patch=…,seed=…` — so a real GPU-hour assessment is possible from the log alone. |
| 8 | No external datasets / pretrained weights / unauthorized downloads | **PASS** | Unchanged from pass D (only `monai.inferers.sliding_window_inference` + our own checkpoint). |

Verification performed (static, non-destructive): `src/train.py` compiles;
notebook is `nbformat`-valid (18 cells); cells 1 & 17 compile.

## Remaining blockers → exact corrective steps (human)

1. **Add the project as a Kaggle *input*.** Create a private Kaggle Dataset from
   the repo contents (`src/`, `configs/`, `requirements.txt`, and optionally
   `checkpoints/`) and add it via **Add Input → Your Datasets**. (A GitHub URL
   alone only imports the notebook, not the repo files.) Required: cell 1 raises a
   clear error otherwise.
2. **Add the competition input.** **Add Input → Competitions → Pixels to
   Prognosis Round 2**, so the data mounts under `/kaggle/input/`.
3. **Enable the GPU.** Notebook settings → Accelerator = **GPU T4** (needed for
   `RUN_TRAINING=True` and AMP).
4. **Run the notebook.** Then confirm: cell 1 prints all four data checks `True`
   and `Copied project …`; cell 17 prints `zip entries : 115` and
   `SUBMISSION VALID`.
5. **Confirm the competition's on-Kaggle file layout** matches
   `train/`, `test_inputs/`, `train_manifest.csv`, `test_case_ids.csv` (cell 1's
   printed checks are the ground truth).

**Not verifiable in this environment (honest limitation):** the notebook was
**not** executed on Kaggle — there is no Kaggle/T4 runtime here — so
"runs end-to-end on Kaggle" remains **NEEDS VERIFICATION** until you run it.
