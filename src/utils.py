"""Shared utilities: config loading, dataset path resolution, logging.

Path resolution note
--------------------
The competition manifests (`train_manifest.csv`) reference files as
``<case>/<case>_<mod>.nii.gz`` but the files actually present on disk use a
plain ``.nii`` extension. `resolve_case_files` therefore tries every candidate
extension in `config.data.extension_candidates`, so the pipeline is robust to
either naming convention.
"""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Re-root config paths when running outside the author's machine.

    The shipped ``config.yaml`` stores the author's absolute paths. On Kaggle the
    repository and the competition data live elsewhere, so these environment
    variables redirect every path without editing the YAML:

    * ``P2P_ROOT`` - path to the repository root.
    * ``P2P_DATA`` - path to the competition data root (the folder holding
      ``train/``, ``test_inputs/``, ``train_manifest.csv``, ``test_case_ids.csv``).
    * ``P2P_CACHE`` - ``0``/``false``/``no``/``off`` disables the preprocessed
      ``.npz`` cache (``preprocessing.cache_preprocessed``), so the ~18 GB cache
      is never written; any other value enables it.

    When none of these variables is set the config is returned unchanged, so
    local runs behave exactly as before.
    """
    root_env = os.environ.get("P2P_ROOT")
    data_env = os.environ.get("P2P_DATA")
    cache_env = os.environ.get("P2P_CACHE")
    if not root_env and not data_env and cache_env is None:
        return cfg

    old_root = str(cfg.get("project", {}).get("root", "")).replace("\\", "/").rstrip("/")

    def _reroot(value: Any) -> Any:
        """Rewrite absolute paths that sit under the original project root."""
        s = str(value).replace("\\", "/")
        if old_root and (s == old_root or s.startswith(old_root + "/")):
            rel = s[len(old_root):].lstrip("/")
            new_root = str(Path(root_env).resolve()).replace("\\", "/") if root_env else old_root
            return str(Path(new_root) / rel) if rel else new_root
        return value

    if root_env:
        cfg["project"]["root"] = str(Path(root_env).resolve())
        for key, val in list(cfg.get("paths", {}).items()):
            cfg["paths"][key] = _reroot(val)
        if "output_dir" in cfg.get("inference", {}):
            cfg["inference"]["output_dir"] = _reroot(cfg["inference"]["output_dir"])
        if "log_file" in cfg.get("compute", {}):
            cfg["compute"]["log_file"] = _reroot(cfg["compute"]["log_file"])
    if data_env:
        data_root = Path(data_env).resolve()
        cfg["paths"]["dataset_root"] = str(data_root)
        cfg["paths"]["train_dir"] = str(data_root / "train")
        cfg["paths"]["test_dir"] = str(data_root / "test_inputs")
        cfg["paths"]["train_manifest"] = str(data_root / "train_manifest.csv")
        cfg["paths"]["test_ids"] = str(data_root / "test_case_ids.csv")
    if cache_env is not None:
        cfg.setdefault("preprocessing", {})["cache_preprocessed"] = \
            cache_env.strip().lower() in {"1", "true", "yes", "on"}
    return cfg


def load_config(path: str | os.PathLike = "configs/config.yaml") -> dict[str, Any]:
    """Load the YAML configuration file (with optional Kaggle path overrides)."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return _apply_env_overrides(cfg)


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Create a console (+ optional file) logger with a consistent format."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int = 42) -> None:
    """Seed python / numpy / torch (torch optional) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # torch not needed for data inspection
        pass


def _find(base: Path, case_id: str, suffix: str, exts: list[str]) -> Path | None:
    """Locate one volume for a case, tolerating the dataset's nesting quirk.

    In ~101/457 cases the modality is a *directory* named ``<case>_<mod>.nii``
    that contains the real volume (e.g. ``00000138_brain_t1.nii``). Normal cases
    are plain files. Both layouts are handled transparently.
    """
    for ext in exts:
        cand = base / case_id / f"{case_id}_{suffix}{ext}"
        if cand.is_file():
            return cand
        if cand.is_dir():
            inner = sorted(list(cand.glob("*.nii.gz")) + list(cand.glob("*.nii")))
            if inner:
                return inner[0]
    return None


def resolve_case_files(
    case_dir: str | os.PathLike,
    case_id: str,
    exts: list[str] | None = None,
    with_seg: bool = True,
) -> dict[str, str | None]:
    """Return absolute paths for all 4 modalities (+seg) of a case.

    Missing files map to ``None`` so callers can detect incompleteness rather
    than crashing.
    """
    exts = exts or [".nii.gz", ".nii"]
    base = Path(case_dir)
    out: dict[str, str | None] = {}
    for mod in MODALITIES:
        p = _find(base, case_id, mod, exts)
        out[mod] = str(p) if p else None
    if with_seg:
        p = _find(base, case_id, "seg", exts)
        out["seg"] = str(p) if p else None
    return out


def read_ids_csv(path: str | os.PathLike) -> list[str]:
    """Read a single-column case_id CSV (skips the header)."""
    import csv

    ids: list[str] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = (row.get("case_id") or "").strip()
            if cid:
                ids.append(cid)
    return ids


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
