"""Phase 3 - Patient-level train/validation split.

Rules enforced:
  * Split is at PATIENT level; no patient appears in both sets.
  * The 115 hidden test cases are never touched here.
  * Fixed random seed (config.project.seed) for reproducibility.
  * Stratified by tumour burden + enhancing-tumour presence so validation
    mirrors the training distribution.

Writes `data/splits/train_val_split.json` and prints a distribution report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_logger, load_config  # noqa: E402

LOGGER = get_logger("make_splits")


def build_strata(df: pd.DataFrame) -> pd.Series:
    """Combine WT-volume quartile with ET-presence into a stratification label."""
    wt = df["wt_voxels"].to_numpy()
    try:
        bins = pd.qcut(wt, q=4, labels=False, duplicates="drop")
    except ValueError:
        bins = np.zeros_like(wt)
    bins = pd.Series(np.nan_to_num(np.asarray(bins, dtype=float)).astype(int), index=df.index)
    et = df["has_et"].astype(int)
    strata = bins.astype(str) + "_et" + et.astype(str)
    # merge any stratum with < 4 members into a catch-all to keep stratify valid
    counts = strata.value_counts()
    rare = counts[counts < 4].index
    strata = strata.where(~strata.isin(rare), "rare")
    return strata


def main() -> None:
    cfg = load_config()
    seed = cfg["project"]["seed"]
    root = Path(cfg["project"]["root"])
    labels_path = root / "label_distribution.csv"
    if not labels_path.exists():
        raise SystemExit("label_distribution.csv not found - run data_validation.py first.")

    labels = pd.read_csv(labels_path)
    manifest = pd.read_csv(cfg["paths"]["train_manifest"])
    ids = manifest["case_id"].astype(str).tolist()
    labels = labels[labels["case_id"].isin(ids)].reset_index(drop=True)
    if len(labels) != len(ids):
        missing = sorted(set(ids) - set(labels["case_id"]))
        raise SystemExit(f"{len(missing)} manifest ids missing label stats, e.g. {missing[:5]}")

    strata = build_strata(labels)
    LOGGER.info("Strata distribution:\n%s", strata.value_counts().to_string())

    val_frac = cfg["validation"]["val_fraction"]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    idx = np.arange(len(labels))
    train_idx, val_idx = next(sss.split(idx, strata))

    train_ids = labels.loc[train_idx, "case_id"].tolist()
    val_ids = labels.loc[val_idx, "case_id"].tolist()
    assert not set(train_ids) & set(val_ids), "Patient leakage between train and val!"

    out = {
        "seed": seed,
        "val_fraction": val_frac,
        "stratify": True,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
    }
    out_path = root / cfg["validation"]["split_file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    # report
    tr = labels[labels["case_id"].isin(train_ids)]
    va = labels[labels["case_id"].isin(val_ids)]
    LOGGER.info("Train=%d  Val=%d  (seed=%d)", len(train_ids), len(val_ids), seed)
    for name, part in [("train", tr), ("val", va)]:
        LOGGER.info(
            "%s: WT vol mean=%.0f median=%.0f | ET present=%.1f%% | no-ET cases=%d",
            name, part["wt_voxels"].mean(), part["wt_voxels"].median(),
            100 * part["has_et"].mean(), int((~part["has_et"]).sum()),
        )
    LOGGER.info("Split written -> %s", out_path)


if __name__ == "__main__":
    main()
