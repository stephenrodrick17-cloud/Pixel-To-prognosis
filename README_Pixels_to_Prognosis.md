# Pixels to Prognosis --- Round 2

## 3D Glioma Sub-region Segmentation from Multimodal MRI

**Competition:** Biogen Shaastra, IIT Madras\
**Task:** Automated 3D brain glioma segmentation\
**Framework:** PyTorch + MONAI\
**Model family:** 3D U-Net\
**Input:** Four co-registered MRI modalities\
**Output:** 3D NIfTI segmentation masks (`.nii.gz`), labels 0--3

------------------------------------------------------------------------

## 1. Project overview

Pixels to Prognosis is a deep-learning pipeline for segmenting glioma
sub-regions from multimodal brain MRI. It uses four MRI sequences as
channels of a 3D input volume and predicts a voxel-wise segmentation
map.

The submitted notebook is designed to run the workflow in a Kaggle
environment:

1.  Locate and copy the project into a writable working directory.
2.  Verify the dataset and runtime environment.
3.  Create a patient-level training/validation split.
4.  Run a GPU memory and throughput pilot.
5.  Train a 3D U-Net from random initialization.
6.  Evaluate a checkpoint on the held-out validation patients.
7.  Run sliding-window inference for the competition test patients.
8.  Generate and verify `predictions.zip`.

The notebook's stated competition constraints are: - No pretrained
weights; model parameters are randomly initialized for a fresh training
run. - No external imaging datasets are used by the pipeline. -
Prediction files preserve the original NIfTI grid, orientation and
affine. - Output masks use integer labels 0--3. - All 115 test IDs are
processed.

> **Important reproducibility note:** The executed notebook contains
> both a fresh training run and a later checkpoint-recovery workflow.
> The final validation and test-inference logs explicitly report loading
> `checkpoints/best_model.pt` at **epoch 26**, reconstructed from a
> checkpoint artifact mounted as a Kaggle input. Therefore, the final
> reported validation metrics and test predictions in this notebook must
> be attributed to that recovered epoch-26 checkpoint. They should not
> be described as the metrics of the fresh training run unless the
> checkpoint provenance is independently confirmed. The training log
> shown in the notebook continues through epoch 33, but the final
> validation/inference commands identify epoch 26 as the checkpoint
> actually evaluated.

------------------------------------------------------------------------

## 2. MRI input modalities

Each patient is represented by four MRI volumes:

  Channel   Modality   Description
  --------- ---------- -----------------------------------
  1         `t1n`      Native T1-weighted MRI
  2         `t1c`      Contrast-enhanced T1-weighted MRI
  3         `t2w`      T2-weighted MRI
  4         `t2f`      T2-FLAIR MRI

The four modalities are loaded as a multimodal 3D input. The training
cases also contain a segmentation file used as the reference label map.

### Input data layout

The notebook expects the competition data under a `participants`
directory:

``` text
participants/
├── train/
│   └── <case_id>/
│       ├── <case_id>_t1n.nii
│       ├── <case_id>_t1c.nii
│       ├── <case_id>_t2w.nii
│       ├── <case_id>_t2f.nii
│       └── <case_id>_seg.nii
├── test_inputs/
│   └── <case_id>/
│       ├── <case_id>_t1n.nii
│       ├── <case_id>_t1c.nii
│       ├── <case_id>_t2w.nii
│       └── <case_id>_t2f.nii
├── train_manifest.csv
└── test_case_ids.csv
```

The exact file naming convention should match the dataset supplied by
the competition.

------------------------------------------------------------------------

## 3. Dataset audit

The notebook ran a forensic validation pass over all 457 training cases
and checked the 115 test IDs.

### Dataset inventory

  Item                                                  Result
  ---------------------------------------- -------------------
  Training cases in manifest                               457
  Training directories found                               457
  Test cases                                               115
  Training shape                             `240 × 240 × 155`
  Cases with all four modalities                           457
  Cases with segmentation masks                            457
  Cases with NaN values                                      0
  Cases with infinite values                                 0
  Cases with an empty modality                               0
  Cases with invalid segmentation labels                     0
  Duplicate training IDs                                     0
  Training IDs missing on disk                               0
  Extra training directories                                 0
  Train/test ID overlap                                      0
  Orientation reported                                     LPS
  Within-case shape consistency                         Passed
  Within-case affine consistency                        Passed

The audit also recorded label distribution and tumour-volume
information:

-   20 training cases had no enhancing-tumour (ET) region.
-   26 training cases had no necrosis region.
-   No cases were reported without oedema or whole-tumour regions.
-   Mean ET volume reported by the audit: 21,373.83 mm³.
-   Median ET volume reported by the audit: 16,658 mm³.
-   Mean WT volume reported by the audit: 94,866.15 mm³.
-   Mean background proportion: 98.9374%.

The notebook writes dataset audit artifacts, including:

-   `dataset_inventory.csv`
-   `patient_quality_report.csv`
-   `label_distribution.csv`
-   `dataset_summary.json`
-   MRI and segmentation-overlay visualizations

These reports are useful for checking data integrity and understanding
class imbalance before training.

------------------------------------------------------------------------

## 4. Train/validation split

The notebook uses a patient-level split rather than splitting individual
slices or patches. This reduces the risk of images from the same patient
appearing in both training and validation.

  Partition      Patients
  ------------ ----------
  Training            365
  Validation           92
  Total               457

Split configuration recorded in the notebook:

-   Random seed: `42`
-   Validation fraction: `0.20`
-   Stratification: enabled
-   Stratification factors: whole-tumour volume quartile and
    enhancing-tumour presence

The split is saved as:

``` text
data/splits/train_val_split.json
```

The notebook reports no patient overlap between the two partitions.

------------------------------------------------------------------------

## 5. Model architecture and training strategy

### Architecture

The project uses a 3D U-Net for volumetric segmentation.

  Configuration                       Value recorded in the notebook
  ----------------------------------- --------------------------------
  Model family                        3D U-Net
  Input channels                      4
  Trainable parameters                Approximately 12.70 million
  Training patch                      `128 × 128 × 128`
  Batch size                          1
  Initialization for fresh training   Random initialization

A 3D model processes spatial context across all three dimensions rather
than treating each MRI slice independently.

### Training strategy documented in the notebook

-   Dice + Cross-Entropy loss.
-   Enhancing-tumour-aware / foreground-aware patch sampling.
-   AdamW optimizer.
-   Cosine learning-rate schedule with warm-up.
-   Automatic Mixed Precision (AMP).
-   Gradient accumulation.
-   Early stopping monitored using validation Dice with emphasis on ET
    performance.
-   Mean Dice tracked alongside the ET-focused monitor.

The executed pilot reported: - GPU: NVIDIA Tesla T4. - Reported VRAM:
15.64 GB. - Patch size: `128 × 128 × 128`. - Batch size: 1. - AMP:
enabled. - Peak VRAM in the 10-step pilot: approximately 2.09 GB after
the initial step.

The preprocessing cache is disabled by default in the Kaggle notebook
because the notebook estimates that the full cache would require
approximately 18.1 GB. It checks available disk space before allowing
the cache to be enabled.

> Exact optimizer hyperparameters, loss weights, channel progression,
> normalization layers and augmentation probabilities should be taken
> from the repository's `configs/config.yaml` and model/training source
> files. They are not inferred or invented in this README.

------------------------------------------------------------------------

## 6. Validation methodology

The final validation command evaluates 92 held-out patients using the
checkpoint identified in the log as **epoch 26**, with test-time
augmentation disabled (`tta=False`).

The notebook reports patient-level metrics for three composite tumour
regions:

-   **WT --- Whole Tumour:** union of tumour labels.
-   **TC --- Tumour Core:** core region, excluding surrounding oedema.
-   **ET --- Enhancing Tumour:** enhancing component.

The evaluation includes:

1.  Dice similarity coefficient.
2.  95th-percentile Hausdorff distance (HD95), reported in millimetres.
3.  Lesion-wise sensitivity.
4.  False-positive connected-component volume.

### Validation results

The following values are copied from the executed validation log:

  Metric                              WT           TC           ET
  ------------------------- ------------ ------------ ------------
  Mean Dice                   **0.8925**   **0.8406**   **0.7928**
  Median Dice                     0.9252       0.9327       0.8848
  Dice standard deviation         0.0884       0.2212       0.2473
  Mean HD95 (mm)                 10.5770       7.0279       6.5882
  Median HD95 (mm)                2.6390       2.0000       1.2071
  Mean lesion sensitivity         0.7215       0.8015       0.7313

False-positive volume for the evaluated regions:

  Metric                                        WT          ET
  ------------------------------------ ----------- -----------
  Mean false-positive volume (mm³)       1304.3261    284.5978
  Median false-positive volume (mm³)        6.5000      5.5000
  Standard deviation (mm³)               5199.5795   1312.4431

The validation run produced: - `dice_results.csv` - `hd95_results.csv` -
`lesion_sensitivity.csv` - `false_positive_analysis.csv` -
`validation_summary.csv` - Validation overlay visualizations

### Interpreting the results

The highest mean Dice was obtained for WT (0.8925), followed by TC
(0.8406) and ET (0.7928). ET has the lowest mean Dice and should be a
priority for further error analysis.

The difference between median and mean scores, especially for TC and ET,
and the large standard deviations indicate variability across patients.
The mean false-positive volumes are also much larger than their medians,
suggesting that a subset of cases contributes disproportionately to
false-positive volume.

These are internal held-out validation results from the notebook. They
are not test-set ground-truth scores and do not establish clinical
performance.

------------------------------------------------------------------------

## 7. Test-time inference

The notebook runs inference on the 115 competition test cases using:

``` text
src/inference.py
```

The executed command is:

``` bash
python src/inference.py --checkpoint checkpoints/best_model.pt
```

The inference workflow:

1.  Loads the four MRI modalities for a test patient.
2.  Loads the trained model checkpoint.
3.  Performs 3D sliding-window inference using MONAI.
4.  Converts model predictions into a discrete label map.
5.  Applies the project's label-hierarchy post-processing.
6.  Saves a NIfTI mask for each test patient.
7.  Creates a prediction visualization gallery.
8.  Packages the masks into `predictions.zip`.

The notebook reports: - Test cases processed: 115/115. - Total inference
time: 150.1 seconds. - Average inference time: approximately 1.31
seconds per case. - Total size of the 115 raw NIfTI predictions:
approximately 7.27 MB. - Test-time augmentation: disabled.

### Output locations

The inference log reports the archive at:

``` text
predictions/predictions.zip
```

The raw masks were found under:

``` text
predictions/raw/
```

The notebook also creates:

``` text
visualizations/test_predictions/test_prediction_gallery.png
```

------------------------------------------------------------------------

## 8. Submission verification

The final verification script is:

``` text
src/verify_submission.py
```

The notebook ran it after inference and reported:

  Check                                 Result
  ------------------------------------- --------
  Expected test IDs                     115
  Archive members                       115
  Raw masks found for cross-reference   115
  Missing entries                       0
  Duplicate entries                     0
  Corrupted ZIP archive                 None
  Empty entries                         0
  Directory entries                     0
  Non-NIfTI entries                     0
  Unexpected entries                    0
  Invalid label values                  0
  Verification errors                   0

The verifier observed label values `{0, 1, 2, 3}` across the archive and
reported:

``` text
RESULT: VALID SUBMISSION
Phase 9 - submission verification SUCCESS
```

This confirms structural and format-level validity according to the
notebook's verifier. It does not confirm a competition rank, a test Dice
score, or clinical validity.

------------------------------------------------------------------------

## 9. Repository structure

The notebook expects a project repository with the following key
components. This is a functional overview; confirm exact filenames
against the repository before treating it as a complete file manifest.

``` text
pixels-to-prognosis/
│
├── configs/
│   └── config.yaml
│
├── src/
│   ├── utils.py
│   ├── data_validation.py
│   ├── make_splits.py
│   ├── build_cache.py
│   ├── train.py
│   ├── validate.py
│   ├── inference.py
│   └── verify_submission.py
│
├── data/
│   └── splits/
│       └── train_val_split.json
│
├── checkpoints/
│   └── best_model.pt
│
├── predictions/
│   ├── raw/
│   └── predictions.zip
│
├── visualizations/
│   ├── validation_overlays/
│   └── test_predictions/
│
├── logs/
├── reports/
└── README.md
```

Generated directories and exact filenames may vary with the repository
version and configuration.

------------------------------------------------------------------------

## 10. Runtime environment

The executed notebook records the following environment:

  Component                          Recorded version / value
  ---------------------------------- --------------------------
  Python                             3.13.16
  PyTorch                            2.11.0+cu130
  MONAI                              1.6.2
  NumPy                              2.1.3
  CUDA runtime reported by PyTorch   13.0
  GPU                                NVIDIA Tesla T4
  GPU memory reported                15.64 GB

The pipeline uses MONAI's `sliding_window_inference` for volumetric
inference.

### Dependencies

The notebook directly confirms the use of PyTorch, NumPy and MONAI. The
project source also imports other libraries for NIfTI I/O,
configuration, metrics and visualization. Use the repository's
dependency file, if present, as the authoritative installation list.

A minimal environment setup pattern is:

``` bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

Install the project's pinned dependencies from its dependency file, for
example:

``` bash
pip install -r requirements.txt
```

The exact compatible PyTorch/CUDA build depends on the machine and GPU
driver. The Kaggle notebook's tested environment should not be assumed
to be identical to every local machine.

------------------------------------------------------------------------

## 11. Running the pipeline in Kaggle

The notebook was authored around Kaggle's read-only input mount and
writable working directory.

### Step 1 --- Attach the inputs

Attach: - The competition dataset containing `train/`, `test_inputs/`,
`train_manifest.csv` and `test_case_ids.csv`. - The project repository
containing `src/` and `configs/`. - Any checkpoint artifact required for
checkpoint-reuse mode.

### Step 2 --- Select the accelerator

Select a GPU accelerator compatible with the notebook. The executed run
explicitly checked for an NVIDIA Tesla T4.

### Step 3 --- Configure paths

The bootstrap cell locates the repository and copies it into:

``` text
/kaggle/working/pixels-to-prognosis
```

The competition data is read from the Kaggle input mount. The notebook
adjusts configuration paths to the mounted dataset.

### Step 4 --- Choose training or checkpoint reuse

The notebook defines:

``` python
RUN_TRAINING = True
USE_TTA = False
```

-   `RUN_TRAINING = True`: execute the training script from random
    initialization.
-   `RUN_TRAINING = False`: skip fresh training and use the checkpoint
    already available at the configured checkpoint path.
-   `USE_TTA`: controls the notebook's inference-time augmentation
    setting where passed through the pipeline.

Do not assume that changing `RUN_TRAINING` alone identifies which
checkpoint was ultimately evaluated. Check the checkpoint path, epoch
printed in the validation/inference logs, and checkpoint provenance.

### Step 5 --- Execute in order

Run the notebook from top to bottom. Its phases include environment
checks, dataset validation, split preparation, optional cache
preparation, pilot execution, training, validation, test inference and
submission verification.

A failed `run_step()` subprocess raises an error and stops the relevant
notebook execution rather than silently continuing.

------------------------------------------------------------------------

## 12. Reproducibility and implementation notes

For a reproducible experiment, preserve:

-   Exact source-code revision.
-   `configs/config.yaml`.
-   Dataset version and manifest.
-   Train/validation split JSON.
-   Random seed.
-   Checkpoint file and SHA-256 checksum.
-   Checkpoint epoch and stored validation metrics.
-   Python, PyTorch, MONAI, NumPy and CUDA versions.
-   Training logs and validation CSV files.
-   Inference settings, including TTA.
-   Final submission archive and verification output.

The notebook uses seed `42` for the patient split. A fixed seed alone
does not guarantee bit-for-bit identical GPU training across different
hardware and software versions.

### Checkpoint provenance warning

The notebook reconstructs `best_model.pt` from a directory mounted under
a Kaggle input dataset. The reconstructed checkpoint reports: - Epoch:
26. - Stored WT Dice: 0.884442. - Stored TC Dice: 0.923214. - Stored ET
Dice: 0.880082. - Stored mean Dice: 0.895913.

The later full validation run reports different values. This is not
necessarily a contradiction: the checkpoint's stored metrics and the
later evaluation are distinct records and may use different evaluation
contexts or implementation details. For a publication or technical
report, retain the checkpoint and validation logs and investigate the
difference rather than merging the two sets of values.

------------------------------------------------------------------------

## 13. Limitations and future work

The notebook demonstrates a functioning competition segmentation
workflow, but several limitations remain:

1.  **ET segmentation:** ET has the lowest mean Dice among the three
    reported regions (0.7928).
2.  **Patient-level variability:** TC and ET have relatively large Dice
    standard deviations.
3.  **False positives:** A small number of validation cases appear to
    contribute large false-positive volumes.
4.  **External validation:** No independent external cohort evaluation
    is demonstrated in this notebook.
5.  **Clinical evaluation:** The results do not establish clinical
    safety, diagnostic accuracy or suitability for clinical
    decision-making.
6.  **Test-set performance:** Test labels are not available in this
    workflow, so no test-set segmentation score can be claimed.
7.  **Checkpoint traceability:** The final evaluation uses the recovered
    epoch-26 checkpoint; its relationship to the fresh training run
    should be documented unambiguously.
8.  **TTA comparison:** The final logged validation and inference runs
    used `tta=False`; a controlled comparison with TTA remains possible.

Potential research extensions include: - Detailed per-patient error
analysis. - ET-focused sampling and loss ablation experiments. -
Controlled test-time augmentation experiments. - Calibration and
uncertainty estimation. - External validation on an independently
governed dataset. - More comprehensive reproducibility and model-card
documentation.

Any proposed improvement should be evaluated on a fixed validation
protocol and reported with the exact checkpoint and configuration used.

------------------------------------------------------------------------

## 14. Responsible use

This project is a research and competition-oriented medical-imaging
system. It is not a clinically approved medical device and must not be
used as a substitute for review by a qualified radiologist or clinician.

Predicted masks are model outputs, not confirmed tumour boundaries or a
diagnosis. Clinical use would require appropriate data governance,
independent validation, robustness testing, human-factors assessment and
applicable regulatory review.

------------------------------------------------------------------------

## 15. Acknowledgements

Developed for **Pixels to Prognosis --- Round 2**, associated with
**Biogen Shaastra, IIT Madras**.

The project uses the competition-provided MRI dataset and the software
libraries specified by its implementation. Dataset access and
redistribution remain subject to the competition's terms and the
dataset's applicable licence.

------------------------------------------------------------------------

## 16. Citation

If you use or refer to this implementation, cite the project repository
and competition materials using the official project details. Add the
repository URL, author list, date, and any required competition citation
here once those details are finalized.

------------------------------------------------------------------------

## 17. Contact and contribution

For questions, reproducibility issues or proposed improvements, open an
issue in the project repository or contact the maintainers through the
repository's official channels.

Contributions should include: - A clear description of the change. -
Reproducible commands and configuration. - Validation evidence where
model behavior changes. - Updated documentation when inputs, outputs or
execution steps change.
