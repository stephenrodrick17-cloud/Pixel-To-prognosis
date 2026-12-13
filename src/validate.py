"""Phase 7 - Patient-level validation and scoring.

For every validation patient computes WT/TC/ET Dice, HD95 (mm), lesion-wise
sensitivity and false-positive component volume, then writes the required CSVs
plus a summary with mean / median / standard deviation.

Usage:
    python src/validate.py --checkpoint checkpoints/best_model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import evaluate_case  # noqa: E402
from utils import get_logger, load_config, resolve_case_files, set_seed  # noqa: E402

LOGGER = get_logger("validate")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-preds", action="store_true")
    args = ap.parse_args()

    import nibabel as nib
    from inference import predict_case
    from model import build_model
    from preprocessing import save_prediction

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    root = Path(cfg["project"]["root"])
    device = torch.device(cfg["compute"]["device"] if torch.cuda.is_available() else "cpu")
    exts = cfg["data"]["extension_candidates"]
    train_dir = Path(cfg["paths"]["train_dir"])

    with open(root / cfg["validation"]["split_file"], encoding="utf-8") as fh:
        val_ids = json.load(fh)["val_ids"]
    if args.limit:
        val_ids = val_ids[:args.limit]

    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    LOGGER.info("Evaluating %d val patients (ckpt epoch %s, tta=%s)",
                len(val_ids), state.get("epoch", "?"), args.tta)

    pred_dir = root / "predictions" / "val"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, cid in enumerate(val_ids, 1):
        res = predict_case(cfg, model, cid, train_dir, device, tta=args.tta)
        pred = res["labels"]
        gt_files = resolve_case_files(train_dir, cid, exts, with_seg=True)
        gt = np.rint(np.asanyarray(nib.load(gt_files["seg"]).dataobj)).astype(np.uint8)
        if gt.shape != pred.shape:
            raise ValueError(f"{cid}: pred {pred.shape} != gt {gt.shape}")
        spacing = tuple(float(z) for z in nib.load(gt_files["seg"]).header.get_zooms()[:3])
        rows.append(evaluate_case(pred, gt, spacing=spacing, case_id=cid).as_dict())
        if args.save_preds:
            save_prediction(pred, res["affine"], str(pred_dir / f"{cid}.nii.gz"))
        if i % 10 == 0 or i == len(val_ids):
            LOGGER.info("Evaluated %d/%d", i, len(val_ids))

    df = pd.DataFrame(rows)
    df.to_csv(root / "dice_results.csv", index=False)

    # -------- region-specific CSV artifacts ------------------------------- #
    df[["case_id", "hd95_WT", "hd95_TC", "hd95_ET", "hdscore_WT", "hdscore_TC", "hdscore_ET"]] \
        .to_csv(root / "hd95_results.csv", index=False)
    df[["case_id", "lesion_sens_WT", "lesion_sens_TC", "lesion_sens_ET",
        "n_lesions_WT", "n_lesions_ET"]].to_csv(root / "lesion_sensitivity.csv", index=False)
    df[["case_id", "fp_vol_WT_mm3", "fp_vol_ET_mm3", "fp_count_WT", "fp_count_ET"]] \
        .to_csv(root / "false_positive_analysis.csv", index=False)

    # -------- summary (mean / median / std) ------------------------------- #
    metric_cols = [c for c in df.columns if c not in ("case_id",)]
    summary_rows = []
    for c in metric_cols:
        vals = df[c].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        summary_rows.append({
            "metric": c,
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "median": float(np.median(finite)) if finite.size else float("nan"),
            "std": float(np.std(finite)) if finite.size else float("nan"),
            "n_inf": int(np.isinf(vals).sum()),
            "n_cases": len(vals),
        })
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(root / "validation_summary.csv", index=False)

    LOGGER.info("=" * 64)
    for _, r in summ.iterrows():
        if r["metric"].startswith(("dice_", "hd95_", "lesion_sens_", "fp_vol_")):
            LOGGER.info("  %-18s mean=%.4f median=%.4f std=%.4f (inf=%d)",
                        r["metric"], r["mean"], r["median"], r["std"], r["n_inf"])
    LOGGER.info("=" * 64)
    LOGGER.info("Wrote dice_results.csv, hd95_results.csv, lesion_sensitivity.csv, "
                "false_positive_analysis.csv, validation_summary.csv")

    # -------- validation overlay gallery ---------------------------------- #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from metrics import region_from_labels

        picks = val_ids[:: max(1, len(val_ids) // 6)][:6]
        fig, axes = plt.subplots(2, 6, figsize=(18, 6))
        for j, cid in enumerate(picks):
            res = predict_case(cfg, model, cid, train_dir, device, tta=args.tta)
            pred = res["labels"]
            gt_files = resolve_case_files(train_dir, cid, exts, with_seg=True)
            gt = np.rint(np.asanyarray(nib.load(gt_files["seg"]).dataobj)).astype(np.uint8)
            t1 = np.asanyarray(nib.load(resolve_case_files(train_dir, cid, exts)["t1c"]).dataobj)
            wt = region_from_labels(gt, "WT")
            z = int(np.argmax(wt.sum(axis=(0, 1)))) if wt.any() else gt.shape[2] // 2
            axes[0, j].imshow(np.rot90(t1[:, :, z]), cmap="gray")
            axes[0, j].imshow(np.rot90(np.ma.masked_where(gt[:, :, z] == 0, gt[:, :, z])),
                              cmap="jet", alpha=0.45, vmin=0, vmax=3)
            axes[0, j].set_title(f"{cid} GT", fontsize=8)
            axes[1, j].imshow(np.rot90(t1[:, :, z]), cmap="gray")
            axes[1, j].imshow(np.rot90(np.ma.masked_where(pred[:, :, z] == 0, pred[:, :, z])),
                              cmap="jet", alpha=0.45, vmin=0, vmax=3)
            axes[1, j].set_title(f"{cid} PRED", fontsize=8)
            for a in (axes[0, j], axes[1, j]):
                a.axis("off")
        plt.tight_layout()
        outp = root / "visualizations" / "validation_overlays" / "val_overlays.png"
        outp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outp, dpi=130)
        plt.close(fig)
        LOGGER.info("Saved validation overlays -> %s", outp)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Overlay gallery skipped: %r", exc)


if __name__ == "__main__":
    main()
