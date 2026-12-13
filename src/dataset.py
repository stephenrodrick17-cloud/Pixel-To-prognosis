"""Phase 2/3 - Patch dataset with foreground-aware sampling.

`BraTSPatchDataset` yields random training patches. `load_case_padded` produces a
whole brain-cropped volume padded to a multiple of the patch size plus the
offsets needed to invert the padding (used for sliding-window validation and
test inference).
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import CaseData, center_crop_or_pad, load_case  # noqa: E402
from utils import load_config, resolve_case_files  # noqa: E402


def _pad_to_at_least(arr: np.ndarray, size) -> np.ndarray:
    pads = [(0, max(0, size[i] - arr.shape[-3 + i])) for i in range(3)]
    if any(p[1] > 0 for p in pads):
        if arr.ndim == 4:
            pad_width = ((0, 0), *pads)
        else:
            pad_width = tuple(pads)
        arr = np.pad(arr, pad_width, mode="constant")
    return arr


def random_patch(image: np.ndarray, seg: np.ndarray, size, center=None):
    """Extract a (possibly foreground-centred) patch, padding if the volume is small."""
    image = _pad_to_at_least(image, size)
    seg = _pad_to_at_least(seg, size)
    d, h, w = image.shape[1:]
    pd, ph, pw = size
    if center is None:
        z = np.random.randint(0, d - pd + 1)
        y = np.random.randint(0, h - ph + 1)
        x = np.random.randint(0, w - pw + 1)
    else:
        z = int(np.clip(center[0] - pd // 2, 0, max(0, d - pd)))
        y = int(np.clip(center[1] - ph // 2, 0, max(0, h - ph)))
        x = int(np.clip(center[2] - pw // 2, 0, max(0, w - pw)))
    return (image[:, z:z + pd, y:y + ph, x:x + pw],
            seg[z:z + pd, y:y + ph, x:x + pw])


def foreground_center(seg: np.ndarray, et_bias: float = 0.5):
    """Pick a voxel to centre a patch on, biased toward the enhancing tumour."""
    if np.random.rand() < et_bias:
        et = np.argwhere(seg == 3)
        if len(et):
            return et[np.random.randint(len(et))]
    fg = np.argwhere(seg > 0)
    if len(fg):
        return fg[np.random.randint(len(fg))]
    return None


class BraTSPatchDataset(Dataset):
    """Random-patch dataset over a list of cases (train) or deterministic eval."""

    def __init__(self, cfg: dict, case_ids: list[str], train: bool = True,
                 samples_per_epoch: int | None = None, augment: bool = True,
                 case_dir: str | None = None):
        self.cfg = cfg
        self.case_ids = list(case_ids)
        self.train = train
        self.do_augment = augment and train
        self.exts = cfg["data"]["extension_candidates"]
        self.case_dir = case_dir or cfg["paths"]["train_dir"]
        self.patch = tuple(cfg["training"]["patch_size"])
        mult = samples_per_epoch if samples_per_epoch is not None else cfg["training"].get("samples_per_epoch", 1)
        self.mult = int(mult) if train else 1
        self._len = len(self.case_ids) * self.mult
        self.fg_prob = 0.7
        # per-worker LRU cache of preprocessed cases; indexing is ordered so that
        # `mult` consecutive samples share a case -> cache hit amortises NIfTI IO.
        self._cache: "OrderedDict[str, CaseData]" = OrderedDict()
        self._cache_size = 4

    def __len__(self):
        return self._len

    def _load(self, cid: str) -> CaseData:
        if cid in self._cache:
            self._cache.move_to_end(cid)
            return self._cache[cid]
        files = resolve_case_files(self.case_dir, cid, self.exts, with_seg=self.train)
        files["case_id"] = cid
        case = load_case(self.cfg, files, with_seg=self.train)
        self._cache[cid] = case
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return case

    def __getitem__(self, idx: int):
        # consecutive `mult` indices map to the same case (locality for the cache)
        ci = (idx // self.mult) % len(self.case_ids)
        cid = self.case_ids[ci]

        case = self._load(cid)
        image, seg = case.image, case.seg
        if seg is None:  # safety: shouldn't happen for train
            seg = np.zeros(image.shape[1:], dtype=np.uint8)

        center = None
        if self.train and np.random.rand() < self.fg_prob:
            center = foreground_center(seg, et_bias=0.5)
        img_p, seg_p = random_patch(image, seg, self.patch, center=center)

        if self.do_augment:
            from augmentations import augment
            img_p, seg_p = augment(img_p, seg_p, self.cfg)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(img_p)).float(),
            "seg": torch.from_numpy(np.ascontiguousarray(seg_p)).long(),
            "case_id": cid,
        }


def load_case_padded(cfg: dict, files: dict, patch, with_seg: bool = False):
    """Load a case and pad (minimally) so the volume is >= the patch ROI.

    Padding only to `max(spatial, patch)` per axis (not to a multiple of the
    patch) keeps the sliding window cheap; MONAI handles arbitrary non-multiple
    sizes internally. `offsets` let callers crop the prediction back to the
    brain region before placing it into the original volume.
    """
    case = load_case(cfg, files, with_seg=with_seg)
    spatial = case.image.shape[1:]
    target = tuple(max(int(spatial[i]), int(patch[i])) for i in range(3))
    image, offsets = center_crop_or_pad(case.image, target)
    seg = None
    if case.seg is not None:
        seg, _ = center_crop_or_pad(case.seg[None], target)
        seg = seg[0]
    return image, seg, offsets, case


if __name__ == "__main__":  # quick self-test
    import time

    cfg = load_config("configs/config.yaml")
    from utils import read_ids_csv
    ids = read_ids_csv(cfg["paths"]["test_ids"])[:3]
    ds = BraTSPatchDataset(cfg, ids, train=False, augment=False,
                           case_dir=cfg["paths"]["test_dir"])
    t = time.time()
    s = ds[0]
    print("patch", s["image"].shape, s["image"].dtype, "seg", s["seg"].shape, f"{time.time()-t:.2f}s")
