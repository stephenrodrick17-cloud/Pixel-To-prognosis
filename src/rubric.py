"""Competition rubric scoring (85 points) for Pixels to Prognosis Round 2.

Aggregates the per-patient metrics produced by `metrics.evaluate_case` into the
official rubric:

  * WT region (labels 1+2+3) : 0-20
  * TC region (labels 1+3)   : 0-20
  * ET region (label 3)      : 0-25
  * Lesion-wise sensitivity  : 0-10   (WT ground-truth lesions)
  * False-positive control   : 0-10   (WT false-positive volume, 10 cm^3 cap)

Per-case region score = (Dice + S_HD) / 2, where S_HD is the 0-1 normalised
HD95. Points = region_points * mean_over_cases(region_score).

NOTE: the competition's exact HD95 normalisation formula is published only on
its Evaluation page. `hdscore_*` (from `metrics.hd_score`) is a documented
fixed-normaliser proxy (1 - min(HD95, N)/N) and is what is used here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REGION_POINTS = {"WT": 20.0, "TC": 20.0, "ET": 25.0}
FP_CLIP_MM3 = 10_000.0  # 10 cm^3
TOTAL_MAX = 85.0


def region_scores(df: pd.DataFrame) -> dict:
    """Per-region mean (Dice + S_HD)/2 over all cases."""
    out = {}
    for r in REGION_POINTS:
        d = df[f"dice_{r}"].to_numpy(dtype=float)
        h = df[f"hdscore_{r}"].to_numpy(dtype=float)
        out[r] = float(np.mean((d + h) / 2.0))
    return out


def rubric_score(df: pd.DataFrame) -> dict:
    """Full 85-point breakdown from a per-case metrics DataFrame."""
    res: dict[str, float] = {}
    total = 0.0
    for r, pts in REGION_POINTS.items():
        s = region_scores(df)[r]
        res[f"S_{r}"] = s
        res[f"pts_{r}"] = pts * s
        total += pts * s

    lesion = 10.0 * float(np.mean(df["lesion_sens_WT"].to_numpy(dtype=float)))
    fp = 10.0 * float(
        np.mean(np.clip(1.0 - df["fp_vol_WT_mm3"].to_numpy(dtype=float) / FP_CLIP_MM3, 0.0, 1.0))
    )
    res["pts_lesion_sens"] = lesion
    res["pts_fp_control"] = fp
    total += lesion + fp
    res["total"] = total
    res["max"] = TOTAL_MAX
    return res


def format_rubric(res: dict) -> str:
    lines = [
        f"  WT region (20): {res['pts_WT']:6.2f}   (S_WT={res['S_WT']:.4f})",
        f"  TC region (20): {res['pts_TC']:6.2f}   (S_TC={res['S_TC']:.4f})",
        f"  ET region (25): {res['pts_ET']:6.2f}   (S_ET={res['S_ET']:.4f})",
        f"  Lesion sens(10): {res['pts_lesion_sens']:6.2f}",
        f"  FP control (10): {res['pts_fp_control']:6.2f}",
        f"  ------------------------------",
        f"  TOTAL:          {res['total']:6.2f} / 85",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    df = pd.read_csv(sys.argv[1])
    print(format_rubric(rubric_score(df)))
