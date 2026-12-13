"""Phase 9 - Test inference and submission generation.

Runs sliding-window inference over the brain-padded volume, optionally averages
softmax probabilities over flip test-time augmentation, applies hierarchy
post-processing, and restores the original 240x240x155 grid + affine.

Produces `<predictions>/raw/<case_id>.nii.gz` and `<predictions>/predictions.zip`.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_case_padded  # noqa: E402
from model import build_model  # noqa: E402
from postprocessing import enforce_hierarchy  # noqa: E402
from preprocessing import place_crop_back, save_prediction  # noqa: E402
from utils import (  # noqa: E402
    get_logger,
    load_config,
    read_ids_csv,
    resolve_case_files,
    set_seed,
)

LOGGER = get_logger("inference")


@torch.no_grad()
def predict_volume(model, image: np.ndarray, patch, num_classes: int, device,
                   overlap: float = 0.5, tta: bool = False, tta_flips=(0, 1, 2)):
    """Return softmax probabilities (num_classes, D, H, W) for one padded volume."""
    from monai.inferers import sliding_window_inference

    model.eval()
    img = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0).to(device)
    roi = tuple(patch)
    amp = device.type == "cuda"

    def _fwd(x):
        with torch.amp.autocast("cuda", enabled=amp):
            return model(x)

    probs = torch.softmax(
        sliding_window_inference(img, roi_size=roi, sw_batch_size=1, predictor=_fwd,
                                 overlap=overlap, mode="gaussian"), dim=1)

    if tta:
        for ax in tta_flips:
            img_f = torch.flip(img, dims=[ax + 2])
            p = torch.softmax(
                sliding_window_inference(img_f, roi_size=roi, sw_batch_size=1,
                                         predictor=_fwd, overlap=overlap, mode="gaussian"), dim=1)
            probs = probs + torch.flip(p, dims=[ax + 2])
        probs = probs / (1 + len(tta_flips))

    return probs[0].cpu().numpy()


def predict_case(cfg, model, case_id: str, case_dir: Path, device, tta: bool = False) -> dict:
    """Segment one case and return the restored full-size label map + affine."""
    exts = cfg["data"]["extension_candidates"]
    patch = tuple(cfg["training"]["patch_size"])
    num_classes = cfg["data"]["num_classes"]
    files = resolve_case_files(case_dir, case_id, exts, with_seg=False)
    files["case_id"] = case_id
    missing = [m for m in cfg["data"]["modalities"] if not files.get(m)]
    if missing:
        raise FileNotFoundError(f"{case_id}: missing modalities {missing}")

    image, _, offsets, case = load_case_padded(cfg, files, patch, with_seg=False)
    probs = predict_volume(model, image, patch, num_classes, device,
                           overlap=cfg["inference"].get("sliding_window_overlap", 0.5),
                           tta=tta, tta_flips=tuple(cfg["inference"].get("tta_flips", [0, 1, 2])))
    labels_padded = probs.argmax(0).astype(np.uint8)
    labels_padded = enforce_hierarchy(labels_padded)

    cropped = place_crop_back(labels_padded, offsets, case.image.shape[1:])
    full = np.zeros(case.orig_shape, dtype=np.uint8)
    full[case.bbox] = cropped
    return {"labels": enforce_hierarchy(full), "affine": case.affine, "case_id": case_id}


def run(cfg: dict, checkpoint: str, out_dir: Path, tta: bool = False, limit: int = 0,
        test: bool = False) -> None:
    from torch.amp import autocast  # available in torch 2.7

    device = torch.device(cfg["compute"]["device"] if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    LOGGER.info("Loaded checkpoint %s (epoch %s)", checkpoint, state.get("epoch", "?"))

    out_dir.mkdir(parents=True, exist_ok=True)
    if test:
        case_dir = Path(cfg["paths"]["test_dir"])
        ids = read_ids_csv(cfg["paths"]["test_ids"])
    else:
        import json
        with open(Path(cfg["project"]["root"]) / cfg["validation"]["split_file"]) as fh:
            ids = json.load(fh)["val_ids"]
        case_dir = Path(cfg["paths"]["train_dir"])
    if limit:
        ids = ids[:limit]

    log_path = Path(cfg["paths"]["logs"]) / ("compute_log.csv")
    t0 = time.time()
    for i, cid in enumerate(ids, 1):
        res = predict_case(cfg, model, cid, case_dir, device, tta=tta)
        save_prediction(res["labels"], res["affine"], str(out_dir / f"{cid}.nii.gz"))
        if i % 10 == 0 or i == len(ids):
            LOGGER.info("Predicted %d/%d", i, len(ids))
    dt = time.time() - t0
    LOGGER.info("Inference on %d cases in %.1fs (%.2fs/case)", len(ids), dt, dt / max(1, len(ids)))
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"inference,{len(ids)},{dt:.1f},tta={tta},ckpt={Path(checkpoint).name}\n")


def make_zip(out_dir: Path, zip_path: Path) -> None:
    """Zip every mask at the archive root (no subfolders)."""
    files = sorted(out_dir.glob("*.nii.gz"))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    LOGGER.info("Wrote %s with %d masks", zip_path, len(files))


def build_prediction_gallery(cfg: dict, out_dir: Path, n: int = 8) -> None:
    """Save a T1c + predicted-label overlay gallery for sample test cases."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    exts = cfg["data"]["extension_candidates"]
    test_dir = Path(cfg["paths"]["test_dir"])
    ids = read_ids_csv(cfg["paths"]["test_ids"])
    picks = ids[:: max(1, len(ids) // n)][:n]

    fig, axes = plt.subplots(1, len(picks), figsize=(2.4 * len(picks), 3.0))
    for j, cid in enumerate(picks):
        t1 = np.asanyarray(nib.load(resolve_case_files(test_dir, cid, exts, with_seg=False)["t1c"]).dataobj)
        pred = np.asanyarray(nib.load(str(out_dir / f"{cid}.nii.gz")).dataobj)
        wt = np.isin(pred, [1, 2, 3])
        z = int(np.argmax(wt.sum(axis=(0, 1)))) if wt.any() else pred.shape[2] // 2
        axes[j].imshow(np.rot90(t1[:, :, z]), cmap="gray")
        axes[j].imshow(np.rot90(np.ma.masked_where(pred[:, :, z] == 0, pred[:, :, z])),
                       cmap="jet", alpha=0.45, vmin=0, vmax=3)
        axes[j].set_title(cid, fontsize=8)
        axes[j].axis("off")
    plt.tight_layout()
    out = Path(cfg["paths"]["visualizations"]) / "test_predictions" / "test_prediction_gallery.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    LOGGER.info("Saved test prediction gallery -> %s", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val", action="store_true", help="predict validation split instead of test")
    ap.add_argument("--no-gallery", action="store_true", help="skip the prediction gallery")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    out_dir = Path(cfg["paths"]["predictions"]) / ("val" if args.val else "raw")
    run(cfg, args.checkpoint, out_dir, tta=args.tta, limit=args.limit, test=not args.val)
    if not args.val:
        make_zip(out_dir, Path(cfg["paths"]["predictions"]) / cfg["inference"]["zip_name"])
        if not args.no_gallery:
            try:
                build_prediction_gallery(cfg, out_dir)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Prediction gallery skipped: %r", exc)


if __name__ == "__main__":
    main()
