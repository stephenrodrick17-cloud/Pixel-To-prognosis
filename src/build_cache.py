"""Build the preprocessed (normalized + brain-cropped) float16 cache.

Reads every train/test case once and writes `data/cache/<case_id>.npz`. After
this, training epochs stream ~40 MB/case instead of re-reading ~90 MB of raw
NIfTI and re-normalising, cutting per-epoch IO by ~2.5x and removing the CPU
normalisation cost from the training loop.

Usage:
    python src/build_cache.py [--workers 4] [--overwrite]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import load_case  # noqa: E402
from utils import get_logger, load_config, read_ids_csv, resolve_case_files  # noqa: E402

LOGGER = get_logger("build_cache")


def _build_one(args):
    cfg, cid, case_dir, with_seg = args
    cache_path = Path(cfg["project"]["root"]) / "data" / "cache" / f"{cid}.npz"
    if cache_path.exists():
        return cid, "cached"
    exts = cfg["data"]["extension_candidates"]
    files = resolve_case_files(case_dir, cid, exts, with_seg=with_seg)
    files["case_id"] = cid
    try:
        load_case(cfg, files, with_seg=with_seg, use_cache=True)
        return cid, "ok"
    except Exception as exc:  # noqa: BLE001
        return cid, f"ERROR {exc!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["preprocessing"]["cache_preprocessed"] = True
    manifest = read_ids_csv(cfg["paths"]["train_manifest"])
    test_ids = read_ids_csv(cfg["paths"]["test_ids"])

    tasks = [(cfg, cid, cfg["paths"]["train_dir"], True) for cid in manifest]
    tasks += [(cfg, cid, cfg["paths"]["test_dir"], False) for cid in test_ids]
    LOGGER.info("Building cache for %d cases (%d train + %d test)",
                len(tasks), len(manifest), len(test_ids))

    ok = err = cached = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_build_one, t) for t in tasks]
        for k, fut in enumerate(as_completed(futures), 1):
            cid, status = fut.result()
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                err += 1
                LOGGER.warning("%s -> %s", cid, status)
            if k % 50 == 0 or k == len(tasks):
                LOGGER.info("cache %d/%d (ok=%d cached=%d err=%d)", k, len(tasks), ok, cached, err)
    LOGGER.info("Cache done: ok=%d cached=%d errors=%d", ok, cached, err)


if __name__ == "__main__":
    main()
