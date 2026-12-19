"""Phase 5/6 - Training loop with compute instrumentation.

Features: random-init 3D U-Net, foreground/ET-aware patch sampling, combined
Dice+CE loss, AdamW + cosine schedule with warmup, mixed precision, gradient
accumulation + clipping, early stopping, checkpointing and CSV experiment logs.

Also implements `--pilot`: a short run that measures VRAM usage and throughput so
the achievable patch/batch on the available GPU can be chosen *before* committing
to a long training run.

Usage:
    python src/train.py --pilot 20
    python src/train.py --epochs 60
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import BraTSPatchDataset  # noqa: E402
from losses import build_loss  # noqa: E402
from model import build_model, count_parameters  # noqa: E402
from utils import get_logger, load_config, set_seed  # noqa: E402

LOGGER = get_logger("train")


# --------------------------------------------------------------------------- #
# Logging helpers
# --------------------------------------------------------------------------- #
def _append_csv(path: Path, row: dict, header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- #
# Validation (fast Dice-only, sliding window)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def quick_val_dice(model, cfg, val_ids, device, max_cases: int = 16) -> dict:
    """Mean patient-level Dice (WT/TC/ET) on a subset via sliding-window inference."""
    from inference import predict_case
    from metrics import dice, region_from_labels
    from utils import resolve_case_files

    import nibabel as nib

    model.eval()
    ids = val_ids[:max_cases] if max_cases else val_ids
    exts = cfg["data"]["extension_candidates"]
    train_dir = Path(cfg["paths"]["train_dir"])
    acc = {"WT": [], "TC": [], "ET": []}
    for cid in ids:
        res = predict_case(cfg, model, cid, train_dir, device, tta=False)
        gt_files = resolve_case_files(train_dir, cid, exts, with_seg=True)
        gt = np.asanyarray(nib.load(gt_files["seg"]).dataobj)
        gt = np.rint(gt).astype(np.uint8)
        pred = res["labels"]
        for region in ("WT", "TC", "ET"):
            acc[region].append(dice(region_from_labels(pred, region),
                                    region_from_labels(gt, region)))
    return {f"val_dice_{k}": float(np.mean(v)) for k, v in acc.items()} | {
        "val_mean_dice": float(np.mean([np.mean(v) for v in acc.values()]))}


# --------------------------------------------------------------------------- #
# Pilot: measure VRAM + throughput
# --------------------------------------------------------------------------- #
def run_pilot(cfg: dict, steps: int, device: torch.device) -> None:
    set_seed(cfg["project"]["seed"])
    patch = tuple(cfg["training"]["patch_size"])
    bs = cfg["training"]["batch_size"]
    LOGGER.info("PILOT | patch=%s batch=%d amp=%s", patch, bs, cfg["training"]["amp"])

    model = build_model(cfg).to(device)
    LOGGER.info("Model params: %.2f M", count_parameters(model) / 1e6)
    criterion = build_loss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                            weight_decay=cfg["training"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["training"]["amp"])
    torch.cuda.reset_peak_memory_stats(device)

    for i in range(steps):
        x = torch.randn(bs, cfg["data"]["in_channels"], *patch, device=device)
        y = torch.randint(0, cfg["data"]["num_classes"], (bs, *patch), device=device)
        t0 = time.time()
        with torch.amp.autocast("cuda", enabled=cfg["training"]["amp"]):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        LOGGER.info("step %d loss=%.4f  %.2fs  peakVRAM=%.2fGB",
                    i + 1, float(loss), dt,
                    torch.cuda.max_memory_allocated(device) / 1e9)
    LOGGER.info("Pilot complete. peak VRAM = %.2f GB", torch.cuda.max_memory_allocated(device) / 1e9)


# --------------------------------------------------------------------------- #
# Main training
# --------------------------------------------------------------------------- #
def train(cfg: dict, device: torch.device) -> None:
    set_seed(cfg["project"]["seed"])
    root = Path(cfg["project"]["root"])
    tr_cfg = cfg["training"]
    train_start = time.time()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with open(root / cfg["validation"]["split_file"], encoding="utf-8") as fh:
        split = json.load(fh)
    train_ids, val_ids = split["train_ids"], split["val_ids"]
    LOGGER.info("Train=%d Val=%d seed=%d", len(train_ids), len(val_ids), split["seed"])

    train_ds = BraTSPatchDataset(cfg, train_ids, train=True)
    train_loader = DataLoader(train_ds, batch_size=tr_cfg["batch_size"], shuffle=True,
                              num_workers=tr_cfg.get("num_workers", 2), pin_memory=True,
                              drop_last=True, persistent_workers=tr_cfg.get("num_workers", 2) > 0)

    model = build_model(cfg).to(device)
    LOGGER.info("Model: %s  params=%.2fM", cfg.get("model", {}).get("arch", "unet"),
                count_parameters(model) / 1e6)
    criterion = build_loss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr_cfg["lr"],
                            weight_decay=tr_cfg["weight_decay"])
    total_steps = max(1, len(train_loader) // tr_cfg["grad_accum_steps"]) * tr_cfg["epochs"]
    warmup = max(1, len(train_loader) // tr_cfg["grad_accum_steps"]) * tr_cfg.get("warmup_epochs", 3)

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=tr_cfg["amp"])

    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    logs_dir = Path(cfg["paths"]["logs"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    best_metric = -1.0
    best_epoch = -1
    no_improve = 0
    patience = tr_cfg["early_stopping"]["patience"]
    monitor = tr_cfg["early_stopping"]["monitor"]
    step = 0

    for epoch in range(1, tr_cfg["epochs"] + 1):
        model.train()
        ep_loss, n_batches = 0.0, 0
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_loader):
            img = batch["image"].to(device, non_blocking=True)
            seg = batch["seg"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=tr_cfg["amp"]):
                logits = model(img)
                loss = criterion(logits, seg) / tr_cfg["grad_accum_steps"]
            scaler.scale(loss).backward()
            if (it + 1) % tr_cfg["grad_accum_steps"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            ep_loss += float(loss) * tr_cfg["grad_accum_steps"]
            n_batches += 1
            if it % 20 == 0:
                LOGGER.info("ep%d it%d/%d loss=%.4f lr=%.2e", epoch, it, len(train_loader),
                            float(loss) * tr_cfg["grad_accum_steps"], sched.get_last_lr()[0])
        train_loss = ep_loss / max(1, n_batches)

        metrics = quick_val_dice(model, cfg, val_ids, device,
                                 max_cases=tr_cfg.get("val_subset", 16))
        val_time = time.time() - t0
        metric = metrics.get(monitor, metrics["val_mean_dice"])

        _append_csv(logs_dir / "training.csv",
                    {"epoch": epoch, "train_loss": round(train_loss, 5),
                     "lr": sched.get_last_lr()[0], "epoch_time_s": round(val_time, 1)}, 
                    ["epoch", "train_loss", "lr", "epoch_time_s"])
        _append_csv(logs_dir / "validation.csv", {"epoch": epoch, **{k: round(v, 5) for k, v in metrics.items()}},
                    ["epoch"] + list(metrics.keys()))

        LOGGER.info("EPOCH %d | train_loss=%.4f | %s=%.4f | mean_dice=%.4f | %.0fs",
                    epoch, train_loss, monitor, metric, metrics["val_mean_dice"], val_time)

        improved = metric > best_metric
        if improved:
            best_metric, best_epoch, no_improve = metric, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics,
                        "cfg": cfg}, ckpt_dir / "best_model.pt")
        else:
            no_improve += 1
        torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics},
                   ckpt_dir / "last.pt")

        if no_improve >= patience:
            LOGGER.info("Early stopping at epoch %d (best %s=%.4f @ ep%d)", epoch, monitor,
                        best_metric, best_epoch)
            break

    _append_csv(logs_dir / "experiments.csv",
                {"run": time.strftime("%Y%m%d-%H%M%S"), "arch": cfg.get("model", {}).get("arch", "unet"),
                 "patch": "x".join(map(str, tr_cfg["patch_size"])), "batch": tr_cfg["batch_size"],
                 "accum": tr_cfg["grad_accum_steps"], "loss": cfg["training"]["loss"]["name"],
                 "best_metric": round(best_metric, 5), "best_epoch": best_epoch,
                 "total_epochs": epoch}, 
                ["run", "arch", "patch", "batch", "accum", "loss", "best_metric", "best_epoch", "total_epochs"])

    # Compute instrumentation: record the real GPU, wall-clock and config so the
    # GPU-hour budget can be assessed from the logs (no estimates, no T4
    # conversions). `source=auto_train` distinguishes this automatically written
    # record from any older hand-entered row in the same file.
    wall = time.time() - train_start
    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    peak_vram = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    with open(logs_dir / "compute_log.csv", "a", encoding="utf-8") as fh:
        fh.write(
            f"training,{epoch},{wall:.1f},source=auto_train,gpu={gpu},"
            f"gpu_total_vram_gb={total_vram:.2f},peak_vram_gb={peak_vram:.2f},"
            f"start_utc={start_utc},end_utc={end_utc},wall_h={wall / 3600:.3f},"
            f"epochs_run={epoch},epochs_allowed={tr_cfg['epochs']},best_epoch={best_epoch},"
            f"best_{monitor}={best_metric:.5f},seed={cfg['project']['seed']},"
            f"amp={tr_cfg['amp']},patch={'x'.join(map(str, tr_cfg['patch_size']))},"
            f"batch={tr_cfg['batch_size']},grad_accum={tr_cfg['grad_accum_steps']},"
            f"cfg_hash={cfg_hash}\n")
    LOGGER.info("Compute log: training %.1fs on %s (%d epochs)", wall, gpu, epoch)

    LOGGER.info("Training done. Best %s=%.4f at epoch %d", monitor, best_metric, best_epoch)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--pilot", type=int, default=0, help="run N synthetic steps to bench VRAM/speed")
    ap.add_argument("--epochs", type=int, default=0, help="override epochs")
    ap.add_argument("--patch", type=int, default=0, help="override cubic patch size")
    ap.add_argument("--base", type=int, default=0, help="override base channels")
    ap.add_argument("--batch", type=int, default=0, help="override batch size")
    ap.add_argument("--seed", type=int, default=0, help="override random seed")
    ap.add_argument("--arch", default="", help="override architecture (unet|resunet|attunet|lightunet)")
    ap.add_argument("--ckpt-dir", default="", help="override checkpoint dir (per-run, non-destructive)")
    ap.add_argument("--log-dir", default="", help="override log dir (per-run)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.patch:
        cfg["training"]["patch_size"] = [args.patch] * 3
    if args.base:
        cfg.setdefault("model", {})["base"] = args.base
    if args.batch:
        cfg["training"]["batch_size"] = args.batch
    if args.seed:
        cfg["project"]["seed"] = args.seed
    if args.arch:
        cfg.setdefault("model", {})["arch"] = args.arch
    if args.ckpt_dir:
        cfg["paths"]["checkpoints"] = str(Path(args.ckpt_dir).resolve())
    if args.log_dir:
        cfg["paths"]["logs"] = str(Path(args.log_dir).resolve())
    device = torch.device(cfg["compute"]["device"] if torch.cuda.is_available() else "cpu")
    LOGGER.info("Device: %s", device)
    if torch.cuda.is_available():
        LOGGER.info("GPU: %s | VRAM %.2f GB", torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    if args.pilot:
        run_pilot(cfg, args.pilot, device)
    else:
        train(cfg, device)


if __name__ == "__main__":
    main()
