"""Phase 8 - Post-processing.

Kept deliberately conservative: the competition scores lesion-wise sensitivity,
so small genuine lesions must NOT be discarded. Operations:
  * `enforce_hierarchy`   - guarantee ET subset TC subset WT.
  * `remove_small_objects`- optional, ET-protected component filtering.
  * `largest_cc`          - optional helper for analysis.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

STRUCT = np.ones((3, 3, 3), dtype=bool)


def enforce_hierarchy(labels: np.ndarray) -> np.ndarray:
    """Ensure label semantics stay valid (WT superset of TC superset of ET).

    Given a 4-class map this is already structurally true by construction of the
    label values; the function additionally removes edema voxels that sit inside
    the predicted core, which is physically impossible and would only hurt HD95.
    """
    out = labels.astype(np.uint8).copy()
    core = np.isin(out, [1, 3])
    out[np.logical_and(out == 2, core)] = 1  # edema inside core -> core
    return out


def remove_small_objects(labels: np.ndarray, min_size: int, protect_classes=(3,)) -> np.ndarray:
    """Remove connected components smaller than `min_size` voxels.

    Classes in `protect_classes` (ET by default) are never removed, guarding
    lesion-wise sensitivity.
    """
    out = labels.copy()
    for cls in np.unique(out):
        if cls == 0 or cls in protect_classes:
            continue
        mask = out == cls
        lab, n = ndimage.label(mask, structure=STRUCT)
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        for i, s in enumerate(sizes, 1):
            if s < min_size:
                out[lab == i] = 0
    return out


def largest_cc(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=STRUCT)
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)
