"""Phase 10 - Quality control and robustness diagnostics (offline).

Separate from the official hidden-test path: this module flags suspicious inputs
and low-confidence / anatomically implausible outputs, and provides corruption
simulations (missing modality, noise, intensity shift) for robustness testing.

The gate returns a decision string; when inputs are unusable it says:
    "Input quality insufficient - expert review required."
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXPECTED_SHAPE = (240, 240, 155)
MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


# --------------------------------------------------------------------------- #
# Reference statistics learned from the training set (Phase 1 artifacts)
# --------------------------------------------------------------------------- #
def load_reference_stats(cfg: dict) -> dict:
    """Per-modality intensity reference from patient_quality_report.csv."""
    import pandas as pd

    path = Path(cfg["project"]["root"]) / "patient_quality_report.csv"
    stats = {}
    if path.exists():
        df = pd.read_csv(path)
        for mod in MODALITIES:
            col = f"{mod}_mean"
            if col in df:
                stats[mod] = {"mean": float(df[col].mean()), "std": float(df[col].std())}
    return stats


# --------------------------------------------------------------------------- #
# Input QC
# --------------------------------------------------------------------------- #
@dataclass
class QCReport:
    case_id: str
    flags: list[str] = field(default_factory=list)
    severity: str = "ok"          # ok | warn | fail
    details: dict = field(default_factory=dict)

    def add(self, flag: str, level: str = "warn"):
        self.flags.append(flag)
        order = {"ok": 0, "warn": 1, "fail": 2}
        if order[level] > order[self.severity]:
            self.severity = level


def check_input(cfg: dict, files: dict, ref_stats: dict | None = None) -> QCReport:
    """Structural + intensity QC on the raw NIfTI files of one case."""
    import nibabel as nib

    cid = str(files.get("case_id", ""))
    rep = QCReport(case_id=cid)
    shas, affines = [], []

    for mod in MODALITIES:
        p = files.get(mod)
        if not p:
            rep.add(f"missing_modality:{mod}", "fail")
            continue
        try:
            img = nib.load(p)
            data = np.asanyarray(img.dataobj)
        except Exception as exc:  # noqa: BLE001
            rep.add(f"unreadable:{mod}", "fail")
            rep.details[f"{mod}_error"] = repr(exc)
            continue
        shas.append(tuple(data.shape[:3]))
        affines.append(np.asarray(img.affine))
        if tuple(data.shape[:3]) != EXPECTED_SHAPE:
            rep.add(f"unexpected_shape:{mod}={data.shape[:3]}", "warn")
        if not np.isfinite(data).all():
            rep.add(f"nonfinite:{mod}", "fail")
        if (data != 0).sum() == 0:
            rep.add(f"empty:{mod}", "fail")
        if ref_stats and mod in ref_stats and np.issubdtype(data.dtype, np.floating):
            nz = data[data != 0]
            if nz.size:
                z = (float(np.median(nz)) - ref_stats[mod]["mean"]) / (ref_stats[mod]["std"] + 1e-6)
                rep.details[f"{mod}_median_z"] = round(z, 2)
                if abs(z) > 5:
                    rep.add(f"intensity_outlier:{mod}", "warn")

    if len(set(shas)) > 1:
        rep.add("shape_mismatch_across_modalities", "fail")
    if affines and not all(np.allclose(affines[0], a, atol=1e-3) for a in affines):
        rep.add("affine_mismatch_across_modalities", "fail")
    rep.details["shapes"] = shas
    return rep


def gate(rep: QCReport) -> str:
    """Translate a QC report into an actionable decision string."""
    if rep.severity == "fail":
        return "Input quality insufficient - expert review required."
    if rep.severity == "warn":
        return "Input usable but flagged - review recommended."
    return "Input passed automated quality control."


# --------------------------------------------------------------------------- #
# Output QC
# --------------------------------------------------------------------------- #
def check_prediction(labels: np.ndarray, probs: np.ndarray | None = None,
                     spacing=(1.0, 1.0, 1.0)) -> QCReport:
    """Anatomical-consistency and confidence QC on a predicted label map."""
    rep = QCReport(case_id="")
    uniq = set(np.unique(labels).tolist())
    if not uniq.issubset({0, 1, 2, 3}):
        rep.add(f"invalid_labels:{sorted(uniq - {0, 1, 2, 3})}", "fail")

    wt = np.isin(labels, [1, 2, 3])
    et = labels == 3
    core = np.isin(labels, [1, 3])
    if et.sum() > 0 and not np.logical_and(et, core).all():
        rep.add("ET_not_subset_of_core", "fail")
    if not np.isin(np.where(wt, labels, 0), [0, 1, 2, 3]).all():
        rep.add("label_outside_WT", "fail")

    vox = float(np.prod(spacing))
    rep.details["WT_mm3"] = float(wt.sum() * vox)
    rep.details["ET_mm3"] = float(et.sum() * vox)
    # implausibly large tumour (> 30% of a 240x240x155 volume)
    if wt.sum() * vox > 0.30 * (240 * 240 * 155 * vox):
        rep.add("implausibly_large_tumour", "warn")
    if probs is not None:
        conf = probs.max(0)
        rep.details["mean_confidence"] = float(conf[wt].mean()) if wt.any() else float(conf.mean())
        if wt.any() and conf[wt].mean() < 0.55:
            rep.add("low_confidence_segmentation", "warn")
    return rep


# --------------------------------------------------------------------------- #
# Robustness simulations
# --------------------------------------------------------------------------- #
def simulate_missing_modality(image: np.ndarray, mod_index: int) -> np.ndarray:
    """Zero out one modality channel (modality-dropout perturbation)."""
    out = image.copy()
    out[mod_index] = 0.0
    return out


def simulate_noise(image: np.ndarray, std: float = 0.3) -> np.ndarray:
    return image + np.random.normal(0, std, size=image.shape).astype(image.dtype)


def simulate_intensity_shift(image: np.ndarray, scale: float = 1.3, shift: float = 0.2) -> np.ndarray:
    return image * scale + shift


def simulate_misalignment(image: np.ndarray, mod_index: int, shift_vox: int = 3) -> np.ndarray:
    """Shift one modality spatially to emulate mis-registration."""
    out = image.copy()
    out[mod_index] = np.roll(out[mod_index], shift_vox, axis=0)
    return out


# --------------------------------------------------------------------------- #
# Runners (Phase 10 deliverables)
# --------------------------------------------------------------------------- #
def _full_labels_from_padded(cfg, model, padded_image, offsets, case, device):
    """Run the model on a padded volume and restore full-size integer labels."""
    from inference import predict_volume
    from preprocessing import place_crop_back

    probs = predict_volume(model, padded_image, tuple(cfg["training"]["patch_size"]),
                           cfg["data"]["num_classes"], device,
                           overlap=cfg["inference"].get("sliding_window_overlap", 0.5))
    labels_padded = probs.argmax(0).astype(np.uint8)
    cropped = place_crop_back(labels_padded, offsets, case.image.shape[1:])
    full = np.zeros(case.orig_shape, dtype=np.uint8)
    full[case.bbox] = cropped
    return full


def run_robustness(cfg: dict, checkpoint: str, n_cases: int = 8) -> None:
    """Degrade the input in controlled ways and re-measure Dice (robustness table)."""
    import json
    from pathlib import Path

    import pandas as pd
    import torch

    from dataset import load_case_padded
    from metrics import dice, region_from_labels
    from model import build_model
    from utils import get_logger, resolve_case_files

    log = get_logger("qc")
    root = Path(cfg["project"]["root"])
    device = torch.device(cfg["compute"]["device"] if torch.cuda.is_available() else "cpu")
    patch = tuple(cfg["training"]["patch_size"])
    exts = cfg["data"]["extension_candidates"]
    train_dir = Path(cfg["paths"]["train_dir"])

    import nibabel as nib
    with open(root / cfg["validation"]["split_file"], encoding="utf-8") as fh:
        ids = json.load(fh)["val_ids"][:n_cases]

    model = build_model(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)

    variants = ["clean", "missing_modality", "noise", "intensity_shift", "misalignment"]
    acc = {v: {"WT": [], "TC": [], "ET": []} for v in variants}
    for cid in ids:
        files = resolve_case_files(train_dir, cid, exts, with_seg=False)
        files["case_id"] = cid
        padded, _, offsets, case = load_case_padded(cfg, files, patch, with_seg=False)
        gtf = resolve_case_files(train_dir, cid, exts, with_seg=True)
        gt = np.rint(np.asanyarray(nib.load(gtf["seg"]).dataobj)).astype(np.uint8)
        perturbed = {
            "clean": padded,
            "missing_modality": simulate_missing_modality(padded, 3),
            "noise": simulate_noise(padded, 0.3),
            "intensity_shift": simulate_intensity_shift(padded, 1.3, 0.2),
            "misalignment": simulate_misalignment(padded, 0, 3),
        }
        for name, img in perturbed.items():
            pred = _full_labels_from_padded(cfg, model, img, offsets, case, device)
            for r in ("WT", "TC", "ET"):
                acc[name][r].append(dice(region_from_labels(pred, r), region_from_labels(gt, r)))

    rows = []
    for name in variants:
        wt = float(np.mean(acc[name]["WT"]))
        tc = float(np.mean(acc[name]["TC"]))
        et = float(np.mean(acc[name]["ET"]))
        rows.append({"corruption": name, "dice_WT": round(wt, 4), "dice_TC": round(tc, 4),
                     "dice_ET": round(et, 4), "dice_mean": round((wt + tc + et) / 3, 4),
                     "n_cases": len(ids)})
        log.info("robustness %-16s WT=%.3f TC=%.3f ET=%.3f mean=%.3f",
                 name, wt, tc, et, (wt + tc + et) / 3)
    out = root / "reports" / "robustness_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("Wrote %s", out)


def run_input_qc(cfg: dict) -> None:
    """Gate every train + test case's inputs and write a QC table."""
    from pathlib import Path

    import pandas as pd

    from utils import get_logger, read_ids_csv, resolve_case_files

    log = get_logger("qc")
    root = Path(cfg["project"]["root"])
    exts = cfg["data"]["extension_candidates"]
    ref = load_reference_stats(cfg)

    jobs = [("train", Path(cfg["paths"]["train_dir"]),
             [ln.strip() for ln in open(cfg["paths"]["train_manifest"], encoding="utf-8").read().splitlines()[1:] if ln.strip()]),
            ("test", Path(cfg["paths"]["test_dir"]), read_ids_csv(cfg["paths"]["test_ids"]))]
    rows = []
    for split, cdir, ids in jobs:
        for cid in ids:
            if split == "train":
                cid = cid.split(",")[0]
            files = resolve_case_files(cdir, cid, exts, with_seg=False)
            files["case_id"] = cid
            rep = check_input(cfg, files, ref)
            rows.append({"split": split, "case_id": cid, "severity": rep.severity,
                         "decision": gate(rep), "flags": ";".join(rep.flags)})
    df = pd.DataFrame(rows)
    out = root / "reports" / "input_qc.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Input QC: %d cases, severity counts = %s", len(df),
             df["severity"].value_counts().to_dict())
    log.info("Wrote %s", out)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 10 - QC and robustness diagnostics")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--mode", choices=["qc", "robustness", "all"], default="all")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--cases", type=int, default=8, help="val cases for robustness")
    args = ap.parse_args()

    from utils import load_config, set_seed
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    if args.mode in ("qc", "all"):
        run_input_qc(cfg)
    if args.mode in ("robustness", "all"):
        run_robustness(cfg, args.checkpoint, n_cases=args.cases)
