"""Inference experiment runner.

Two stages, so the (slow) network pass is done once and post-processing can be
swept for free:

  infer : run sliding-window inference on the validation split and cache the
          softmax probability maps (float16) under `experiments/probs_<tag>/`.
  eval  : load the cached probabilities, apply a post-processing recipe, score
          every validation case with `metrics.evaluate_case` and print the
          rubric breakdown (`rubric.rubric_score`).

Example
-------
    python src/run_experiment.py infer --tag base --overlap 0.5
    python src/run_experiment.py eval  --tag base --min-size-wt 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nibabel as nib  # noqa: E402
from scipy import ndimage  # noqa: E402

from metrics import evaluate_case  # noqa: E402
from postprocessing import enforce_hierarchy  # noqa: E402
from preprocessing import place_crop_back  # noqa: E402
from rubric import format_rubric, rubric_score  # noqa: E402
from utils import (  # noqa: E402
    get_logger,
    load_config,
    resolve_case_files,
    set_seed,
)

# NOTE: torch-dependent imports (torch, dataset, model, inference) are done
# lazily inside stage_infer so that pool workers can import this module cheaply
# (they only need numpy/scipy/nibabel for scoring cached probabilities).

STRUCT = np.ones((3, 3, 3), dtype=bool)
LOGGER = get_logger("experiment")


# --------------------------------------------------------------------------- #
# Post-processing
# --------------------------------------------------------------------------- #
def postprocess(labels: np.ndarray, min_size_wt: int = 0, min_size_et: int = 0,
                max_far_mm: float = 0.0, spacing=(1.0, 1.0, 1.0),
                keep_largest: bool = False) -> np.ndarray:
    """Component-level refinement of a 0-3 label map.

    min_size_wt : drop WT components smaller than this many voxels (main kept).
    min_size_et : drop ET components smaller than this many voxels.
    max_far_mm  : drop WT components whose closest approach to the main WT
                  component exceeds this distance (mm).
    keep_largest: keep only the single largest WT component.
    """
    out = labels.astype(np.uint8).copy()
    wt = np.isin(out, [1, 2, 3])
    lab, n = ndimage.label(wt, structure=STRUCT)

    if n > 1 and (min_size_wt > 0 or max_far_mm > 0.0 or keep_largest):
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        main = int(np.argmax(sizes)) + 1
        dt = None
        if max_far_mm > 0.0:
            dt = ndimage.distance_transform_edt(lab != main, sampling=spacing)
        for i in range(1, n + 1):
            if i == main:
                continue
            drop = False
            if keep_largest:
                drop = True
            if min_size_wt > 0 and sizes[i - 1] < min_size_wt:
                drop = True
            if dt is not None and float(dt[lab == i].min()) > max_far_mm:
                drop = True
            if drop:
                out[lab == i] = 0

    if min_size_et > 0:
        et = out == 3
        le, ne = ndimage.label(et, structure=STRUCT)
        if ne > 0:
            sizes = ndimage.sum(np.ones_like(le), le, index=np.arange(1, ne + 1))
            for i in range(1, ne + 1):
                if sizes[i - 1] < min_size_et:
                    out[le == i] = 0

    return enforce_hierarchy(out)


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def _val_ids(cfg):
    root = Path(cfg["project"]["root"])
    with open(root / cfg["validation"]["split_file"], encoding="utf-8") as fh:
        return json.load(fh)["val_ids"]


def _split_ids(cfg, split):
    """Return (case_ids, case_dir) for 'val' (train split) or 'test'."""
    if split == "test":
        from utils import read_ids_csv
        return read_ids_csv(cfg["paths"]["test_ids"]), Path(cfg["paths"]["test_dir"])
    return _val_ids(cfg), Path(cfg["paths"]["train_dir"])


def stage_infer(cfg, checkpoint, tag, overlap, tta, limit, case_dir=None, split="val"):
    import torch
    from dataset import load_case_padded
    from inference import predict_volume
    from model import build_model

    device = torch.device(cfg["compute"]["device"] if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device)
    model = build_model(state.get("cfg", cfg) if isinstance(state, dict) else cfg).to(device)
    model.load_state_dict(state["model"] if "model" in state else state)
    LOGGER.info("Loaded %s (epoch %s)", checkpoint, state.get("epoch", "?"))

    exts = cfg["data"]["extension_candidates"]
    patch = tuple(cfg["training"]["patch_size"])
    ncls = cfg["data"]["num_classes"]
    ids, default_dir = _split_ids(cfg, split)
    ids = ids[: (limit or None)]
    train_dir = Path(case_dir or default_dir)

    out = Path(cfg["project"]["root"]) / "experiments" / f"probs_{tag}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_done = 0
    for i, cid in enumerate(ids, 1):
        dst = out / f"{cid}.npz"
        if dst.exists():
            n_done += 1
            continue
        files = resolve_case_files(train_dir, cid, exts, with_seg=False)
        files["case_id"] = cid
        image, _, offsets, case = load_case_padded(cfg, files, patch, with_seg=False)
        probs = predict_volume(model, image, patch, ncls, device, overlap=overlap, tta=tta)
        probs_bbox = place_crop_back(probs, offsets, case.image.shape[1:])
        np.savez_compressed(
            dst,
            probs=probs_bbox.astype(np.float16),
            bbox=np.array([[s.start, s.stop] for s in case.bbox], dtype=np.int64),
            orig_shape=np.array(case.orig_shape, dtype=np.int64),
            affine=np.asarray(case.affine),
        )
        if i % 5 == 0 or i == len(ids):
            dt = time.time() - t0
            LOGGER.info("infer %d/%d  (%.2fs/case)", i, len(ids), dt / max(1, i - n_done))
    LOGGER.info("cached probs -> %s", out)


def _load_gt(cfg, cid, exts, train_dir):
    gt_files = resolve_case_files(train_dir, cid, exts, with_seg=True)
    gt = np.rint(np.asanyarray(nib.load(gt_files["seg"]).dataobj)).astype(np.uint8)
    spacing = tuple(float(z) for z in nib.load(gt_files["seg"]).header.get_zooms()[:3])
    return gt, spacing


_WORKER: dict = {}


def _init_eval_worker(config_path: str) -> None:
    cfg = load_config(config_path)
    _WORKER["cfg"] = cfg
    _WORKER["exts"] = cfg["data"]["extension_candidates"]
    _WORKER["train_dir"] = Path(cfg["paths"]["train_dir"])
    _WORKER["prob_root"] = Path(cfg["project"]["root"]) / "experiments"


def _labels_from_probs(probs: np.ndarray, dec: dict) -> np.ndarray:
    """Turn softmax probs into a 0-3 label map.

    mode='argmax' : plain per-voxel argmax (baseline).
    mode='region' : independent region thresholds (BraTS-style). WT/TC/ET are
                    thresholded separately and merged with the hierarchy
                    ET(3) > core(1) > edema(2); this often recovers small
                    enhancing-tumour voxels that argmax assigns to core.
    """
    if dec["mode"] == "argmax":
        return probs.argmax(0).astype(np.uint8)
    p1, p2, p3 = probs[1], probs[2], probs[3]
    wt = (p1 + p2 + p3) > dec["wt"]
    tc = (p1 + p3) > dec["tc"]
    et = p3 > dec["et"]
    lab = np.zeros(probs.shape[1:], dtype=np.uint8)
    lab[wt] = 2
    lab[tc] = 1
    lab[et] = 3
    return lab


def _load_probs(prob_root: Path, probs_tags: list[str], cid: str):
    """Load and average one case's probability maps across several cached models.

    Returns (mean_probs_bbox, bbox, orig_shape). Averaging softmax maps from
    diverse checkpoints (seed / architecture) is the ensemble step.
    """
    acc = None
    bbox = orig_shape = None
    for t in probs_tags:
        d = np.load(prob_root / f"probs_{t}" / f"{cid}.npz", allow_pickle=True)
        p = d["probs"].astype(np.float32)
        acc = p if acc is None else acc + p
        bbox = [slice(int(a), int(b)) for a, b in d["bbox"]]
        orig_shape = tuple(int(s) for s in d["orig_shape"])
    return acc / len(probs_tags), bbox, orig_shape


def _eval_case(task) -> dict:
    """Score one cached case (top-level so it is picklable for the pool)."""
    probs_tags, pp, dec, cid = task
    cfg = _WORKER["cfg"]
    probs_bbox, bbox, orig_shape = _load_probs(_WORKER["prob_root"], probs_tags, cid)

    labels_bbox = _labels_from_probs(probs_bbox, dec)
    labels_bbox = postprocess(labels_bbox, spacing=(1.0, 1.0, 1.0), **pp)
    full = np.zeros(orig_shape, dtype=np.uint8)
    full[tuple(bbox)] = labels_bbox
    full = enforce_hierarchy(full)
    gt, spacing_gt = _load_gt(cfg, cid, _WORKER["exts"], _WORKER["train_dir"])
    return evaluate_case(full, gt, spacing=spacing_gt, case_id=cid).as_dict()


def stage_eval(cfg, tag, pp, limit, save_preds=False, jobs=1, config_path="configs/config.yaml",
               probs_tag=None, dec=None):
    exts = cfg["data"]["extension_candidates"]
    ids = _val_ids(cfg)[: (limit or None)]
    train_dir = Path(cfg["paths"]["train_dir"])
    probs_tags = [t.strip() for t in (probs_tag or tag).split(",") if t.strip()]
    dec = dec or {"mode": "argmax", "wt": 0.5, "tc": 0.5, "et": 0.5}
    prob_root = Path(cfg["project"]["root"]) / "experiments"

    if jobs and jobs > 1 and not save_preds:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_eval_worker,
                                 initargs=(config_path,)) as ex:
            rows = []
            for k, r in enumerate(ex.map(_eval_case, [(probs_tags, pp, dec, cid) for cid in ids]), 1):
                rows.append(r)
                if k % 25 == 0 or k == len(ids):
                    LOGGER.info("eval %d/%d", k, len(ids))
    else:
        rows = []
        for i, cid in enumerate(ids, 1):
            probs_bbox, bbox, orig_shape = _load_probs(prob_root, probs_tags, cid)
            spacing = (1.0, 1.0, 1.0)  # volumes are 1 mm isotropic

            labels_bbox = _labels_from_probs(probs_bbox, dec)
            labels_bbox = postprocess(labels_bbox, spacing=spacing, **pp)

            full = np.zeros(orig_shape, dtype=np.uint8)
            full[tuple(bbox)] = labels_bbox
            full = enforce_hierarchy(full)

            gt, spacing_gt = _load_gt(cfg, cid, exts, train_dir)
            if gt.shape != full.shape:
                raise ValueError(f"{cid}: {full.shape} != {gt.shape}")
            rows.append(evaluate_case(full, gt, spacing=spacing_gt, case_id=cid).as_dict())

            if save_preds:
                pred_dir = Path(cfg["project"]["root"]) / "experiments" / f"preds_{tag}"
                pred_dir.mkdir(parents=True, exist_ok=True)
                img = nib.Nifti1Image(full, np.asarray(d["affine"]))
                img.set_data_dtype(np.uint8)
                nib.save(img, str(pred_dir / f"{cid}.nii.gz"))
            if i % 10 == 0 or i == len(ids):
                LOGGER.info("eval %d/%d", i, len(ids))

    df = pd.DataFrame(rows)
    res = rubric_score(df)
    LOGGER.info("\n%s\n%s", "=" * 40, format_rubric(res))
    outdir = Path(cfg["project"]["root"]) / "experiments" / f"eval_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "per_case.csv", index=False)
    with open(outdir / "rubric.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    return df, res


def stage_apply(cfg, probs_tags, split, out_dir, pp, dec, limit=0):
    """Write final `<case_id>.nii.gz` masks from cached (ensembled) probabilities.

    Applies the chosen decision rule + post-processing and zips the result. Used
    to turn a validated val recipe into the test submission.
    """
    import zipfile

    prob_root = Path(cfg["project"]["root"]) / "experiments"
    ids, _ = _split_ids(cfg, split)
    ids = ids[: (limit or None)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, cid in enumerate(ids, 1):
        probs_bbox, bbox, orig_shape = _load_probs(prob_root, probs_tags, cid)
        affine = np.asarray(np.load(prob_root / f"probs_{probs_tags[0]}" / f"{cid}.npz",
                                    allow_pickle=True)["affine"])
        labels_bbox = _labels_from_probs(probs_bbox, dec)
        labels_bbox = postprocess(labels_bbox, spacing=(1.0, 1.0, 1.0), **pp)
        full = np.zeros(orig_shape, dtype=np.uint8)
        full[tuple(bbox)] = labels_bbox
        full = enforce_hierarchy(full)
        img = nib.Nifti1Image(full, affine)
        img.set_data_dtype(np.uint8)
        nib.save(img, str(out_dir / f"{cid}.nii.gz"))
        if i % 10 == 0 or i == len(ids):
            LOGGER.info("apply %d/%d", i, len(ids))

    files = sorted(out_dir.glob("*.nii.gz"))
    zip_path = out_dir.parent / (out_dir.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    LOGGER.info("Wrote %s with %d masks", zip_path, len(files))
    return len(files)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["infer", "eval", "apply"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--case-dir", default=None)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", default="", help="apply output dir (default: <predictions>/raw)")
    # post-processing knobs
    ap.add_argument("--min-size-wt", type=int, default=0)
    ap.add_argument("--min-size-et", type=int, default=0)
    ap.add_argument("--max-far-mm", type=float, default=0.0)
    ap.add_argument("--keep-largest", action="store_true")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="parallel workers for eval")
    ap.add_argument("--probs", default=None, help="probs cache tag(s) to read, comma-separated for an ensemble (default: --tag)")
    # decision rule (argmax baseline, or independent region thresholds)
    ap.add_argument("--decision", choices=["argmax", "region"], default="argmax")
    ap.add_argument("--wt-thresh", type=float, default=0.5)
    ap.add_argument("--tc-thresh", type=float, default=0.5)
    ap.add_argument("--et-thresh", type=float, default=0.5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])

    pp = dict(min_size_wt=args.min_size_wt, min_size_et=args.min_size_et,
              max_far_mm=args.max_far_mm, keep_largest=args.keep_largest)
    dec = dict(mode=args.decision, wt=args.wt_thresh, tc=args.tc_thresh, et=args.et_thresh)
    probs_tags = [t.strip() for t in (args.probs or args.tag).split(",") if t.strip()]

    if args.stage == "infer":
        stage_infer(cfg, args.checkpoint, args.tag, args.overlap, args.tta, args.limit,
                    case_dir=args.case_dir, split=args.split)
    elif args.stage == "eval":
        stage_eval(cfg, args.tag, pp, args.limit, save_preds=args.save_preds,
                   jobs=args.jobs, config_path=args.config, probs_tag=args.probs, dec=dec)
    else:
        out_dir = args.out or (Path(cfg["paths"]["predictions"]) / "raw")
        stage_apply(cfg, probs_tags, args.split, out_dir, pp, dec, limit=args.limit)


if __name__ == "__main__":
    main()
