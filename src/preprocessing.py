"""Phase 2 - Preprocessing pipeline.

Design decisions (evidence-driven, see Phase 1 report):
  * All volumes are already 240x240x155, 1 mm isotropic, LPS-oriented and
    co-registered within a case -> we do NOT resample. Only normalize + crop.
  * Non-zero-region z-score normalization per modality (BraTS standard). The
    background (voxel == 0) is kept exactly at 0 so it stays semantically
    "outside brain".
  * Robust intensity clipping at configurable percentiles before z-scoring.
  * Crop to the union-of-modalities brain bounding box (margin padded). This
    removes ~85% empty space and makes 96^3 patches carry real tumour content.
  * Masks are never interpolated (identity grid) -> labels preserved exactly.

Public API
----------
load_case(cfg, files, with_seg) -> CaseData
center_crop_or_pad(vol, target) -> (padded, offsets)
place_back(cropped, bbox, orig_shape) -> full-size array
save_prediction(labels, affine, path)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# --------------------------------------------------------------------------- #
# Normalization / masking helpers
# --------------------------------------------------------------------------- #
def robust_normalize(vol: np.ndarray, clip_percentile=(0.5, 99.5)) -> np.ndarray:
    """Clip to nonzero intensity percentiles then z-score over nonzero voxels.

    Background (vol == 0) is left exactly 0.
    """
    vol = vol.astype(np.float32)
    mask = vol != 0
    if not mask.any():
        return vol
    nz = vol[mask]
    lo, hi = (float(v) for v in np.percentile(nz, clip_percentile))
    vol = np.clip(vol, lo, hi)
    nz = vol[mask]
    mean, std = float(nz.mean()), float(nz.std())
    if std < 1e-8:
        std = 1.0
    out = np.zeros_like(vol, dtype=np.float32)
    out[mask] = (nz - mean) / std
    return out.astype(np.float32, copy=False)


def brain_bbox(mask: np.ndarray, margin: int = 4) -> tuple[slice, slice, slice]:
    """Bounding box of a boolean mask, expanded by `margin` (clamped)."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return tuple(slice(0, s) for s in mask.shape)  # type: ignore[return-value]
    mins, maxs = coords.min(0), coords.max(0) + 1
    slices = []
    for i in range(3):
        a = max(0, int(mins[i]) - margin)
        b = min(mask.shape[i], int(maxs[i]) + margin)
        slices.append(slice(a, b))
    return tuple(slices)  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Crop / pad utilities (invertible)
# --------------------------------------------------------------------------- #
def _axis_plan(n: int, t: int) -> tuple[int, int, int]:
    """Return (src_start, src_len, dst_start) for crop-or-pad on one axis."""
    if n >= t:
        return (n - t) // 2, t, 0
    pad = t - n
    return 0, n, pad // 2


def center_crop_or_pad(vol: np.ndarray, target: tuple[int, int, int]) -> tuple[np.ndarray, tuple]:
    """Centre-crop (if larger) or centre-pad (if smaller) on the last 3 axes.

    Returns the result and an `offsets` tuple usable by `place_crop_back`.
    """
    spatial = vol.shape[-3:]
    out = np.zeros(vol.shape[:-3] + tuple(target), dtype=vol.dtype)
    offset = []
    src = []
    for i in range(3):
        s_start, s_len, d_start = _axis_plan(spatial[i], target[i])
        src.append(slice(s_start, s_start + s_len))
        offset.append((d_start, s_start, s_len))
    src = tuple(src)
    dst = tuple(slice(o[0], o[0] + o[2]) for o in offset)
    out[(..., *dst)] = vol[(..., *src)]
    return out, tuple(offset)


def place_crop_back(cropped: np.ndarray, offsets: tuple, orig_shape: tuple[int, int, int]) -> np.ndarray:
    """Invert `center_crop_or_pad`, returning an array of `orig_shape`.

    Each offset entry is (d_start, s_start, s_len): `d_start` indexes the target
    (padded/cropped) grid -> `cropped`, `s_start` indexes the original grid ->
    the output. `center_crop_or_pad` did `out[d_start:...] = vol[s_start:...]`,
    so the inverse must do `recovered[s_start:...] = cropped[d_start:...]`.
    """
    out = np.zeros(cropped.shape[:-3] + tuple(orig_shape), dtype=cropped.dtype)
    src = tuple(slice(o[0], o[0] + o[2]) for o in offsets)  # into cropped (target grid)
    dst = tuple(slice(o[1], o[1] + o[2]) for o in offsets)  # into out (original grid)
    out[(..., *dst)] = cropped[(..., *src)]
    return out


# --------------------------------------------------------------------------- #
# Case loading
# --------------------------------------------------------------------------- #
@dataclass
class CaseData:
    case_id: str
    image: np.ndarray                      # (4, d, h, w) float32, cropped
    seg: Optional[np.ndarray] = None       # (d, h, w) uint8, cropped
    bbox: tuple = field(default_factory=tuple)
    orig_shape: tuple = (240, 240, 155)
    affine: np.ndarray = field(default_factory=lambda: np.eye(4))
    zooms: tuple = (1.0, 1.0, 1.0)


def load_case(cfg: dict, files: dict, with_seg: bool = True,
              use_cache: bool | None = None) -> CaseData:
    """Load, normalize and brain-crop one case.

    When `preprocessing.cache_preprocessed` is enabled, a float16 `.npz` cache of
    the normalized+cropped volume is used / written under `data/cache/`. This is
    what makes iterating over the 46 GB dataset during training feasible.
    """
    import nibabel as nib

    use_cache = cfg["preprocessing"].get("cache_preprocessed", False) if use_cache is None else use_cache
    cache_dir = None
    cache_path = None
    case_id = str(files.get("case_id", ""))
    if use_cache and case_id:
        cache_dir = Path(cfg["project"]["root"]) / "data" / "cache"
        cache_path = cache_dir / f"{case_id}.npz"
        if cache_path.exists():
            d = np.load(cache_path, allow_pickle=True)
            return CaseData(
                case_id=case_id,
                image=d["image"].astype(np.float32),
                seg=(None if not with_seg or "seg" not in d else d["seg"].astype(np.uint8)),
                bbox=tuple(slice(int(a), int(b)) for a, b in d["bbox"]),
                orig_shape=tuple(int(s) for s in d["orig_shape"]),
                affine=d["affine"],
                zooms=tuple(float(z) for z in d["zooms"]),
            )

    mods = cfg["data"]["modalities"]
    pre = cfg["preprocessing"]
    clip = tuple(pre.get("clip_percentile", [0.5, 99.5]))

    imgs, affine = [], None
    for m in mods:
        img = nib.load(files[m])
        if affine is None:
            affine = np.asarray(img.affine)
        arr = np.asanyarray(img.dataobj).astype(np.float32)
        imgs.append(robust_normalize(arr, clip))
    stack = np.stack(imgs, axis=0)  # (4, D, H, W)

    seg = None
    if files.get("seg"):
        seg = np.asanyarray(nib.load(files["seg"]).dataobj)
        seg = np.rint(seg).astype(np.uint8)

    orig_shape = stack.shape[1:]
    bbox = (slice(0, orig_shape[0]), slice(0, orig_shape[1]), slice(0, orig_shape[2]))
    if pre.get("crop_to_brain", True):
        mask = (stack != 0).any(axis=0)
        bbox = brain_bbox(mask, pre.get("crop_margin", 4))
        stack = stack[(..., *bbox)]
        if seg is not None:
            seg = seg[bbox]

    zooms = tuple(float(z) for z in nib.load(files[mods[0]]).header.get_zooms()[:3])

    if cache_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        bbox_arr = np.array([[s.start, s.stop] for s in bbox], dtype=np.int64)
        payload = {"image": stack.astype(np.float16), "bbox": bbox_arr,
                   "orig_shape": np.array(orig_shape), "affine": np.asarray(affine),
                   "zooms": np.array(zooms)}
        if seg is not None:
            payload["seg"] = seg
        np.savez(cache_path, **payload)

    return CaseData(
        case_id=case_id,
        image=np.ascontiguousarray(stack),
        seg=None if seg is None else np.ascontiguousarray(seg),
        bbox=bbox,
        orig_shape=tuple(orig_shape),
        affine=np.asarray(affine),
        zooms=zooms,
    )


def save_prediction(labels: np.ndarray, affine: np.ndarray, path: str) -> None:
    """Write an integer-label NIfTI preserving the reference affine."""
    import nibabel as nib

    img = nib.Nifti1Image(labels.astype(np.uint8), np.asarray(affine))
    img.set_data_dtype(np.uint8)
    nib.save(img, path)
