"""Phase 9 - Submission verification.

Independently validates the deliverable by reading the NIfTI masks stored
*inside* ``predictions.zip`` (extracted to a temporary directory one member at a
time, so the originals are never overwritten), rather than relying on the
on-disk copies or the archive listing alone.

Per archive member it checks that:
  * exactly the 115 expected test IDs are present - no missing, duplicate,
    unexpected, directory or non-NIfTI entries,
  * every member is non-empty and the archive CRC integrity is intact,
  * the mask opens as NIfTI and matches its T1 reference in shape and affine,
  * every label value is an integer in {0,1,2,3}.

`main()` returns 0 only when every check passes and 1 otherwise, so the Kaggle
notebook (which runs it via ``subprocess.run(check=True)``) aborts on any
failure.

Usage:
    python src/verify_submission.py
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_logger, load_config, read_ids_csv, resolve_case_files  # noqa: E402

LOGGER = get_logger("verify")

# The competition ships exactly this many test cases.
EXPECTED_TEST_IDS = 115
VALID_LABELS = {0, 1, 2, 3}


def _check_member(path: Path, ref_path: str, nib) -> tuple[str | None, list[int]]:
    """Open one archived mask and compare it to its T1 reference.

    Returns ``(error, labels_seen)``; ``error`` is None when the mask is valid.
    """
    img = nib.load(str(path))
    ref = nib.load(str(ref_path))
    arr = np.asanyarray(img.dataobj)
    if arr.size == 0:
        return "empty array", []
    if tuple(arr.shape) != tuple(ref.shape):
        return f"shape {tuple(arr.shape)} != reference {tuple(ref.shape)}", []
    if not np.allclose(img.affine, ref.affine, atol=1e-3):
        return "affine differs from the T1 reference", []
    if arr.dtype.kind not in "ui":
        return f"non-integer dtype {arr.dtype}", []
    labels = sorted(int(v) for v in np.unique(arr))
    bad = [v for v in labels if v not in VALID_LABELS]
    if bad:
        return f"labels outside {{0,1,2,3}}: {bad[:5]}", labels
    return None, labels


def main() -> int:
    import nibabel as nib

    cfg = load_config("configs/config.yaml")
    exts = cfg["data"]["extension_candidates"]
    test_ids = read_ids_csv(cfg["paths"]["test_ids"])
    test_dir = Path(cfg["paths"]["test_dir"])
    zpath = Path(cfg["paths"]["predictions"]) / cfg["inference"]["zip_name"]

    expected = len(test_ids)
    expected_names = {f"{cid}.nii.gz" for cid in test_ids}
    errors: list[str] = []
    label_values: Counter = Counter()

    if not zpath.exists():
        LOGGER.error("submission archive not found: %s", zpath)
        LOGGER.info("RESULT            : INVALID SUBMISSION")
        return 1

    with zipfile.ZipFile(zpath) as zf:
        infos = zf.infolist()
        names = [i.filename for i in infos]
        name_set = set(names)
        corrupt = zf.testzip()                    # None == CRC integrity OK

        duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
        directories = [n for n in names if n.endswith("/")]
        non_nifti = [n for n in names if not n.endswith(".nii.gz")]
        unexpected = sorted(name_set - expected_names)
        missing = sorted(expected_names - name_set)
        zero_byte = [i.filename for i in infos if i.file_size == 0]

        if corrupt is not None:
            errors.append(f"zip CRC corrupt at: {corrupt}")
        if expected != EXPECTED_TEST_IDS:
            errors.append(f"expected test IDs: {expected}, required {EXPECTED_TEST_IDS}")
        for label, items in (("duplicate entries", duplicates),
                             ("directory entries", directories),
                             ("non-NIfTI entries", non_nifti),
                             ("unexpected entries", unexpected),
                             ("missing entries", missing),
                             ("empty entries", zero_byte)):
            if items:
                errors.append(f"{label}: {items[:5]} (total {len(items)})")

        # Inspect every archived mask. Each member is extracted on its own and
        # removed immediately, so peak temporary usage is one volume and the
        # originals in predictions/raw are never touched.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for cid in test_ids:
                name = f"{cid}.nii.gz"
                if name not in name_set:
                    continue
                zf.extract(name, tmp_dir)
                extracted = tmp_dir / name
                ref = resolve_case_files(test_dir, cid, exts, with_seg=False)["t1n"]
                err, labels = _check_member(extracted, ref, nib)
                if err:
                    errors.append(f"{cid}: {err}")
                else:
                    label_values.update(labels)
                extracted.unlink()

    ok = expected == EXPECTED_TEST_IDS and not errors

    raw_dir = Path(cfg["paths"]["predictions"]) / "raw"
    disk_masks = len(list(raw_dir.glob("*.nii.gz")))

    LOGGER.info("=" * 60)
    LOGGER.info("archive           : %s", zpath)
    LOGGER.info("expected test IDs : %d (required %d)", expected, EXPECTED_TEST_IDS)
    LOGGER.info("archive members   : %d", len(names))
    LOGGER.info("masks on disk     : %d (raw/, cross-reference only)", disk_masks)
    LOGGER.info("zip integrity     : %s", "OK" if corrupt is None else f"CORRUPT:{corrupt}")
    LOGGER.info("duplicate entries : %d %s", len(duplicates), duplicates[:5])
    LOGGER.info("directory entries : %d %s", len(directories), directories[:5])
    LOGGER.info("non-NIfTI entries : %d %s", len(non_nifti), non_nifti[:5])
    LOGGER.info("unexpected entries: %d %s", len(unexpected), unexpected[:5])
    LOGGER.info("missing entries   : %d %s", len(missing), missing[:5])
    LOGGER.info("empty entries     : %d %s", len(zero_byte), zero_byte[:5])
    LOGGER.info("label values seen : %s", dict(sorted(label_values.items())))
    LOGGER.info("errors            : %d %s", len(errors), errors[:5])
    LOGGER.info("RESULT            : %s", "VALID SUBMISSION" if ok else "INVALID SUBMISSION")
    LOGGER.info("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
