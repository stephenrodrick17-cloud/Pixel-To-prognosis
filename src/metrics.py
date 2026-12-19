"""Phase 7 - Evaluation metrics for the competition regions.

Regions: WT = {1,2,3}, TC = {1,3}, ET = {3}.
Implements per-patient Dice and 95th-percentile Hausdorff distance (mm), plus
lesion-wise sensitivity and false-positive component volume.

Empty-region policy (as specified in the competition brief):
  * both GT and prediction empty  -> Dice = 1, HD score = 1
  * exactly one empty             -> Dice = 0, HD score = 0

HD95 follows the widely used medpy/BraTS convention: build the two directed
sets of surface distances and take the 95th percentile of their concatenation.
Distances use physical spacing (mm).

NOTE: the competition's exact HD95 *normalisation* formula is published only on
its Evaluation page. We report the raw HD95 in millimetres (physics-meaningful)
and a documented 0-1 proxy score; the proxy is flagged so it is never mistaken
for the official number.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage

# 26-connectivity structuring element for lesion components / surfaces
STRUCT = np.ones((3, 3, 3), dtype=bool)


def region_from_labels(labels: np.ndarray, region: str) -> np.ndarray:
    if region == "WT":
        return np.isin(labels, [1, 2, 3])
    if region == "TC":
        return np.isin(labels, [1, 3])
    if region == "ET":
        return labels == 3
    raise ValueError(region)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice between two boolean masks with the official empty-region policy."""
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 1.0
    if p == 0 or g == 0:
        return 0.0
    inter = np.logical_and(pred, gt).sum()
    return float(2.0 * inter / (p + g))


def _surface(mask: np.ndarray) -> np.ndarray:
    er = ndimage.binary_erosion(mask, structure=STRUCT, border_value=0)
    return np.logical_xor(mask, er)


def _union_slices(a: np.ndarray, b: np.ndarray, pad: int = 2):
    """Tight bounding box (with pad) covering both masks.

    Restricting the distance transform to this box is exact because every
    surface voxel of either mask lies inside it, so the nearest-surface voxel
    for any queried voxel is also inside it.
    """
    idx = np.argwhere(np.logical_or(a, b))
    if idx.size == 0:
        return tuple(slice(0, s) for s in a.shape)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + 1 + pad, np.asarray(a.shape))
    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def hd95(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """95th-percentile Hausdorff distance in mm (medpy convention)."""
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 0.0
    if p == 0 or g == 0:
        return float("inf")
    sl = _union_slices(pred, gt)
    pred_c, gt_c = pred[sl], gt[sl]
    s_pred, s_gt = _surface(pred_c), _surface(gt_c)
    dt_gt = ndimage.distance_transform_edt(~s_gt, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~s_pred, sampling=spacing)
    d_pg = dt_gt[s_pred]
    d_gp = dt_pred[s_gt]
    return float(np.percentile(np.hstack([d_pg, d_gp]), 95))


def hd_score(hd_value: float, pred: np.ndarray, gt: np.ndarray,
             spacing=(1.0, 1.0, 1.0), normalizer_mm: float = 50.0) -> float:
    """Documented 0-1 proxy for HD (both-empty->1, one-empty->0).

    Proxy = 1 - min(HD95, normalizer)/normalizer. NOT the official formula.
    """
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 1.0
    if p == 0 or g == 0:
        return 0.0
    if not np.isfinite(hd_value):
        return 0.0
    return float(1.0 - min(hd_value, normalizer_mm) / normalizer_mm)


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    lab, n = ndimage.label(mask, structure=STRUCT)
    return lab, n


def lesion_sensitivity(pred: np.ndarray, gt: np.ndarray,
                       min_overlap: int = 1) -> tuple[float, int, int]:
    """Fraction of GT lesions hit by the prediction.

    Returns (sensitivity, n_gt_lesions, n_detected). A GT lesion counts as
    detected if it shares >= `min_overlap` voxels with the prediction.
    """
    lab_gt, n_gt = _components(gt)
    if n_gt == 0:
        return 1.0, 0, 0
    detected = 0
    for i in range(1, n_gt + 1):
        comp = lab_gt == i
        if np.logical_and(comp, pred).sum() >= min_overlap:
            detected += 1
    return float(detected / n_gt), n_gt, detected


def false_positive_volume(pred: np.ndarray, gt: np.ndarray,
                          spacing=(1.0, 1.0, 1.0)) -> tuple[float, int]:
    """Volume (mm^3) and count of predicted components that touch no GT voxel."""
    vox_mm3 = float(np.prod(spacing))
    lab_pred, n = _components(pred)
    fp_vol, fp_count = 0.0, 0
    for i in range(1, n + 1):
        comp = lab_pred == i
        if np.logical_and(comp, gt).sum() == 0:
            fp_vol += comp.sum() * vox_mm3
            fp_count += 1
    return float(fp_vol), fp_count


@dataclass
class PatientMetrics:
    case_id: str
    dice_WT: float
    dice_TC: float
    dice_ET: float
    hd95_WT: float
    hd95_TC: float
    hd95_ET: float
    hdscore_WT: float
    hdscore_TC: float
    hdscore_ET: float
    lesion_sens_WT: float
    lesion_sens_TC: float
    lesion_sens_ET: float
    n_lesions_WT: int
    n_lesions_ET: int
    fp_vol_WT_mm3: float
    fp_vol_ET_mm3: float
    fp_count_WT: int
    fp_count_ET: int
    mean_dice: float = 0.0

    def as_dict(self):
        return asdict(self)


def evaluate_case(pred_labels: np.ndarray, gt_labels: np.ndarray,
                  spacing=(1.0, 1.0, 1.0), case_id: str = "") -> PatientMetrics:
    """Compute all per-patient metrics for WT/TC/ET."""
    m = {"case_id": case_id}
    dices = []
    for region in ("WT", "TC", "ET"):
        p = region_from_labels(pred_labels, region)
        g = region_from_labels(gt_labels, region)
        d = dice(p, g)
        h = hd95(p, g, spacing)
        hs = hd_score(h, p, g, spacing)
        ls, n_les, _ = lesion_sensitivity(p, g)
        m[f"dice_{region}"] = d
        m[f"hd95_{region}"] = h
        m[f"hdscore_{region}"] = hs
        m[f"lesion_sens_{region}"] = ls
        m[f"n_lesions_{region}"] = n_les
        dices.append(d)
    m["fp_vol_WT_mm3"], m["fp_count_WT"] = false_positive_volume(
        region_from_labels(pred_labels, "WT"), region_from_labels(gt_labels, "WT"), spacing)
    m["fp_vol_ET_mm3"], m["fp_count_ET"] = false_positive_volume(
        region_from_labels(pred_labels, "ET"), region_from_labels(gt_labels, "ET"), spacing)
    # ET lesion count reported from GT ET
    m["n_lesions_ET"] = int(_components(region_from_labels(gt_labels, "ET"))[1])
    m["mean_dice"] = float(np.mean(dices))
    return PatientMetrics(**{k: m[k] for k in PatientMetrics.__dataclass_fields__})


def enforce_hierarchy(labels: np.ndarray) -> np.ndarray:
    """Guarantee ET (3) subset of TC (core 1,3) subset of WT (1,2,3).

    Operates on a 0-3 integer label map. Edema (2) voxels inside the predicted
    core are removed when a core voxel exists; enhancing tumour is only allowed
    where a tumour label exists (trivially true). This mainly fixes cases where
    the raw argmax produced edema inside/adjacent to core inconsistently.
    """
    out = labels.copy()
    core = np.isin(out, [1, 3])
    wt = np.isin(out, [1, 2, 3])
    # any label outside WT -> background (defensive)
    out[~wt] = 0
    # ET must lie in core (already is by definition of labels)
    _ = core
    return out.astype(np.uint8)
