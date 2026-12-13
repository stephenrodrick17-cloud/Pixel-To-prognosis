"""Phase 1 - Dataset forensic inspection.

Produces (under `<root>/`):
  - dataset_inventory.csv          one row per train case: files present, shapes, affines
  - patient_quality_report.csv     one row per case: NaNs, empty vols, intensity stats
  - label_distribution.csv         one row per case: voxel counts / volumes per class
  - dataset_summary.json           aggregate statistics + manifest consistency
  - visualizations/gallery_mri.png multimodal mid-slice montage
  - visualizations/gallery_overlay.png ground-truth overlay montage

Usage:
    python src/data_validation.py [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    MODALITIES,
    get_logger,
    load_config,
    read_ids_csv,
    resolve_case_files,
    save_json,
)

LOGGER = get_logger("data_validation")


# --------------------------------------------------------------------------- #
# Per-case worker
# --------------------------------------------------------------------------- #
def _load_stats(path: str | None) -> dict:
    """Load a NIfTI volume and return compact descriptive stats (no array kept)."""
    import nibabel as nib

    if path is None:
        return {"present": False}
    try:
        img = nib.load(path)
        data = np.asanyarray(img.dataobj)
        finite = np.isfinite(data)
        n = data.size
        n_nan = int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
        n_inf = int(np.isinf(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
        nz = data[finite & (data != 0)]
        if nz.size > 0:
            p = np.percentile(nz, [0.5, 50, 99.5])
            nz_mean, nz_std = float(nz.mean()), float(nz.std())
            imin, imax = float(nz.min()), float(nz.max())
        else:
            p = [0.0, 0.0, 0.0]
            nz_mean = nz_std = imin = imax = 0.0
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        return {
            "present": True,
            "shape": tuple(int(s) for s in data.shape[:3]),
            "dtype": str(data.dtype),
            "zooms": zooms,
            "affine": [list(map(float, r)) for r in np.asarray(img.affine)],
            "axcodes": "".join(nib.aff2axcodes(img.affine)),
            "n_voxels": int(n),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "n_nonzero": int(nz.size),
            "empty": bool(nz.size == 0),
            "vmin": imin,
            "vmax": imax,
            "p05": float(p[0]),
            "p50": float(p[1]),
            "p995": float(p[2]),
            "nz_mean": nz_mean,
            "nz_std": nz_std,
        }
    except Exception as exc:  # noqa: BLE001
        return {"present": True, "error": repr(exc)}


def inspect_case(args: tuple[str, str, list[str]]) -> tuple[dict, dict]:
    """Inspect one train case. Returns (inventory_row, quality+label_row)."""
    case_id, train_dir, exts = args
    files = resolve_case_files(train_dir, case_id, exts, with_seg=True)

    inv: dict = {"case_id": case_id}
    for mod in MODALITIES + ["seg"]:
        inv[f"{mod}_file"] = Path(files[mod]).name if files[mod] else None
        inv[f"{mod}_present"] = files[mod] is not None

    # --- load modalities -------------------------------------------------- #
    mod_stats = {mod: _load_stats(files[mod]) for mod in MODALITIES}
    shapes = [mod_stats[m]["shape"] for m in MODALITIES if mod_stats[m].get("present")]
    affines = [mod_stats[m]["affine"] for m in MODALITIES if mod_stats[m].get("present")]
    shapes_consistent = len(set(shapes)) == 1 and len(shapes) == len(MODALITIES)
    affines_consistent = all(
        np.allclose(affines[0], a, atol=1e-3) for a in affines
    ) if affines else False

    if shapes:
        inv["shape"] = shapes[0] if shapes_consistent else str(shapes)
    inv["n_modalities_present"] = int(sum(mod_stats[m].get("present", False) for m in MODALITIES))
    inv["shapes_consistent"] = bool(shapes_consistent)
    inv["affines_consistent"] = bool(affines_consistent)
    inv["orientation"] = mod_stats[MODALITIES[0]].get("axcodes")

    # --- labels ----------------------------------------------------------- #
    seg = _load_stats(files["seg"])
    inv["seg_present"] = seg.get("present", False)

    row: dict = {"case_id": case_id}
    # registration / integrity flags
    row["n_modalities_present"] = inv["n_modalities_present"]
    row["shapes_consistent"] = shapes_consistent
    row["affines_consistent"] = affines_consistent
    any_nan = sum(mod_stats[m].get("n_nan", 0) for m in MODALITIES)
    any_inf = sum(mod_stats[m].get("n_inf", 0) for m in MODALITIES)
    row["n_nan_modalities"] = int(any_nan)
    row["n_inf_modalities"] = int(any_inf)
    row["any_empty_modality"] = any(mod_stats[m].get("empty", True) for m in MODALITIES)
    for mod in MODALITIES:
        s = mod_stats[mod]
        row[f"{mod}_mean"] = round(s.get("nz_mean", np.nan), 3)
        row[f"{mod}_std"] = round(s.get("nz_std", np.nan), 3)
        row[f"{mod}_p50"] = round(s.get("p50", np.nan), 3)
        row[f"{mod}_p995"] = round(s.get("p995", np.nan), 3)

    # label stats need the actual seg array
    label_row: dict = {"case_id": case_id}
    if seg.get("present") and files["seg"]:
        import nibabel as nib

        lab = np.asanyarray(nib.load(files["seg"]).dataobj)
        uniq = sorted(int(u) for u in np.unique(lab))
        label_row["unique_labels"] = str(uniq)
        label_row["labels_valid"] = set(uniq).issubset({0, 1, 2, 3})
        zooms = seg.get("zooms", (1.0, 1.0, 1.0))
        vox_mm3 = float(np.prod(zooms))
        total = int(lab.size)
        label_row["total_voxels"] = total
        for c in range(4):
            cnt = int((lab == c).sum())
            label_row[f"voxels_c{c}"] = cnt
            label_row[f"pct_c{c}"] = round(100.0 * cnt / total, 4)
            label_row[f"vol_mm3_c{c}"] = round(cnt * vox_mm3, 2)
        label_row["wt_voxels"] = int(np.isin(lab, [1, 2, 3]).sum())
        label_row["tc_voxels"] = int(np.isin(lab, [1, 3]).sum())
        label_row["et_voxels"] = int((lab == 3).sum())
        label_row["has_necrosis"] = bool((lab == 1).any())
        label_row["has_edema"] = bool((lab == 2).any())
        label_row["has_et"] = bool((lab == 3).any())
        label_row["has_wt"] = bool(np.isin(lab, [1, 2, 3]).any())
        label_row["tumour_pct"] = round(100.0 * label_row["wt_voxels"] / total, 4)

    return inv, {**row, **label_row}


# --------------------------------------------------------------------------- #
# Visual galleries
# --------------------------------------------------------------------------- #
def _best_slice(label: np.ndarray) -> int:
    wt = np.isin(label, [1, 2, 3])
    counts = wt.sum(axis=(0, 1))
    return int(np.argmax(counts)) if counts.any() else label.shape[2] // 2


def build_galleries(cfg: dict, case_ids: list[str], n_cases: int = 6) -> None:
    """Save a multimodal MRI montage and a ground-truth overlay montage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    vis_dir = Path(cfg["paths"]["visualizations"])
    vis_dir.mkdir(parents=True, exist_ok=True)
    train_dir = cfg["paths"]["train_dir"]
    exts = cfg["data"]["extension_candidates"]
    picks = case_ids[:: max(1, len(case_ids) // n_cases)][:n_cases]

    fig, axes = plt.subplots(len(picks), 4, figsize=(10, 2.5 * len(picks)))
    for i, cid in enumerate(picks):
        files = resolve_case_files(train_dir, cid, exts, with_seg=True)
        for j, mod in enumerate(MODALITIES):
            ax = axes[i, j]
            if files[mod]:
                vol = np.asanyarray(nib.load(files[mod]).dataobj)
                sl = vol[:, :, _best_slice(np.asanyarray(nib.load(files["seg"]).dataobj))]
                ax.imshow(np.rot90(sl), cmap="gray")
            ax.set_title(f"{cid} {mod}" if i == 0 else mod, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    fig.savefig(vis_dir / "gallery_mri.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, cid in zip(axes.ravel(), picks):
        files = resolve_case_files(train_dir, cid, exts, with_seg=True)
        if not files["t1n"]:
            continue
        t1 = np.asanyarray(nib.load(files["t1n"]).dataobj)
        seg = np.asanyarray(nib.load(files["seg"]).dataobj)
        z = _best_slice(seg)
        ax.imshow(np.rot90(t1[:, :, z]), cmap="gray")
        overlay = np.rot90(seg[:, :, z])
        masked = np.ma.masked_where(overlay == 0, overlay)
        ax.imshow(masked, cmap="jet", alpha=0.45, vmin=0, vmax=3)
        ax.set_title(f"{cid} (slice {z})", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(vis_dir / "gallery_overlay.png", dpi=120)
    plt.close(fig)
    LOGGER.info("Saved galleries -> %s", vis_dir)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="inspect only first N cases")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exts = cfg["data"]["extension_candidates"]
    train_dir = cfg["paths"]["train_dir"]
    root = Path(cfg["project"]["root"])

    # ---- manifest consistency ------------------------------------------- #
    manifest = pd.read_csv(cfg["paths"]["train_manifest"])
    manifest_ids = manifest["case_id"].astype(str).tolist()
    test_ids = read_ids_csv(cfg["paths"]["test_ids"])
    disk_train = sorted(p.name for p in Path(train_dir).iterdir() if p.is_dir())

    LOGGER.info("Manifest train ids: %d | disk train dirs: %d", len(manifest_ids), len(disk_train))
    LOGGER.info("Test ids: %d", len(test_ids))
    dup_train = [x for x in set(manifest_ids) if manifest_ids.count(x) > 1]
    missing_on_disk = sorted(set(manifest_ids) - set(disk_train))
    extra_on_disk = sorted(set(disk_train) - set(manifest_ids))
    overlap = sorted(set(disk_train) & set(test_ids))

    if args.limit:
        case_ids = manifest_ids[: args.limit]
    else:
        case_ids = manifest_ids

    # ---- per-case inspection -------------------------------------------- #
    tasks = [(cid, train_dir, exts) for cid in case_ids]
    inv_rows, qa_rows = [], []
    if args.workers and args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(inspect_case, t): t[0] for t in tasks}
            for k, fut in enumerate(as_completed(futures), 1):
                inv, qa = fut.result()
                inv_rows.append(inv)
                qa_rows.append(qa)
                if k % 25 == 0 or k == len(tasks):
                    LOGGER.info("Inspected %d/%d cases", k, len(tasks))
    else:
        for k, t in enumerate(tasks, 1):
            inv, qa = inspect_case(t)
            inv_rows.append(inv)
            qa_rows.append(qa)
            if k % 25 == 0 or k == len(tasks):
                LOGGER.info("Inspected %d/%d cases", k, len(tasks))

    inventory = pd.DataFrame(inv_rows).sort_values("case_id").reset_index(drop=True)
    quality = pd.DataFrame(qa_rows).sort_values("case_id").reset_index(drop=True)

    # split label distribution columns from quality report
    label_cols = ["case_id"] + [c for c in quality.columns
                                if c.startswith(("voxels_c", "pct_c", "vol_mm3_c",
                                                 "wt_voxels", "tc_voxels", "et_voxels",
                                                 "has_", "tumour_pct", "unique_labels",
                                                 "labels_valid", "total_voxels"))]
    labels = quality[label_cols].copy()
    quality_only = quality.drop(columns=[c for c in label_cols if c != "case_id"])

    inventory.to_csv(root / "dataset_inventory.csv", index=False)
    quality_only.to_csv(root / "patient_quality_report.csv", index=False)
    labels.to_csv(root / "label_distribution.csv", index=False)

    # ---- aggregate summary ---------------------------------------------- #
    shapes = inventory["shape"].astype(str).value_counts().to_dict()
    summary = {
        "n_train_manifest": len(manifest_ids),
        "n_train_dirs_on_disk": len(disk_train),
        "n_test_ids": len(test_ids),
        "inspection_limit": args.limit or len(case_ids),
        "manifest_ids_duplicated": dup_train,
        "manifest_ids_missing_on_disk": missing_on_disk,
        "extra_dirs_not_in_manifest": extra_on_disk,
        "train_test_id_overlap": overlap,
        "train_shape_distribution": shapes,
        "all_shapes_consistent_within_case": bool(inventory["shapes_consistent"].all()),
        "all_affines_consistent_within_case": bool(inventory["affines_consistent"].all()),
        "orientation_distribution": inventory["orientation"].value_counts().to_dict(),
        "cases_with_any_nan": int((quality_only["n_nan_modalities"] > 0).sum()),
        "cases_with_any_inf": int((quality_only["n_inf_modalities"] > 0).sum()),
        "cases_with_empty_modality": int(quality_only["any_empty_modality"].sum()),
        "cases_all_4_modalities_present": int((inventory["n_modalities_present"] == 4).sum()),
        "cases_seg_present": int(inventory["seg_present"].sum()),
    }
    if "labels_valid" in labels:
        summary["cases_with_invalid_labels"] = int((~labels["labels_valid"]).sum())
    if "has_wt" in labels:
        summary["cases_without_et"] = int((~labels["has_et"]).sum())
        summary["cases_without_necrosis"] = int((~labels["has_necrosis"]).sum())
        summary["cases_without_edema"] = int((~labels["has_edema"]).sum())
        summary["cases_without_wt"] = int((~labels["has_wt"]).sum())
        summary["et_vol_mm3_mean"] = round(float(labels["vol_mm3_c3"].mean()), 2)
        summary["et_vol_mm3_median"] = round(float(labels["vol_mm3_c3"].median()), 2)
        summary["wt_vol_mm3_mean"] = round(float(labels["wt_voxels"].mean()), 2)
        summary["bg_pct_mean"] = round(float(labels["pct_c0"].mean()), 4)

    save_json(summary, root / "dataset_summary.json")

    LOGGER.info("=" * 60)
    for k, v in summary.items():
        LOGGER.info("  %s: %s", k, v)
    LOGGER.info("=" * 60)

    build_galleries(cfg, manifest_ids)
    LOGGER.info("Phase 1 complete. Artifacts written to %s", root)


if __name__ == "__main__":
    main()
