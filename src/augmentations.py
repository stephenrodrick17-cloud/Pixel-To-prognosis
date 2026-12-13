"""Phase 5 - Anatomically-valid 3D augmentations.

Only transformations that preserve, or plausibly preserve, tumour realism are
used: axis flips, in-plane 90-degree rotations, smooth intensity scale/shift,
gamma, mild Gaussian noise and small spatial affine jitter. Aggressive warps
that destroy anatomy are deliberately excluded.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def random_flip(image: np.ndarray, seg: np.ndarray, axes=(0, 1, 2)):
    for ax in axes:
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=ax + 1)  # +1: channel dim first for image
            seg = np.flip(seg, axis=ax)
    return np.ascontiguousarray(image), np.ascontiguousarray(seg)


def random_rot90(image: np.ndarray, seg: np.ndarray):
    """Random 90-degree rotation in the axial plane (dims 0, 1 of the patch)."""
    k = np.random.randint(0, 4)
    if k:
        image = np.rot90(image, k, axes=(1, 2))
        seg = np.rot90(seg, k, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(seg)


def random_intensity(image: np.ndarray, scale_range=(0.9, 1.1), shift_range=(-0.1, 0.1),
                     gamma_range=(0.7, 1.5), apply_per_modality: bool = True):
    c = image.shape[0]
    for ch in range(c):
        if apply_per_modality or ch == 0:
            s = np.random.uniform(*scale_range)
            b = np.random.uniform(*shift_range)
            g = np.random.uniform(*gamma_range)
            v = image[ch]
            v = np.sign(v) * (np.abs(v) ** g)
            image[ch] = v * s + b
    return image


def random_gaussian_noise(image: np.ndarray, std: float = 0.1, prob: float = 0.15):
    if np.random.rand() < prob:
        image = image + np.random.normal(0, std, size=image.shape).astype(image.dtype)
    return image


def random_affine(image: np.ndarray, seg: np.ndarray, prob: float = 0.3,
                  max_rot_deg: float = 10.0, scale_range=(0.9, 1.1)):
    """Small 3D affine jitter (rotation + isotropic scale) about the patch centre."""
    if np.random.rand() >= prob:
        return image, seg
    angles = np.deg2rad(np.random.uniform(-max_rot_deg, max_rot_deg, size=3))
    scale = np.random.uniform(*scale_range)
    # build rotation matrix
    ca, cb, cc = np.cos(angles), np.cos(angles), np.cos(angles)
    sa, sb, sc = np.sin(angles), np.sin(angles), np.sin(angles)
    Rx = np.array([[1, 0, 0], [0, ca[0], -sa[0]], [0, sa[0], ca[0]]])
    Ry = np.array([[cb[1], 0, sb[1]], [0, 1, 0], [-sb[1], 0, cb[1]]])
    Rz = np.array([[cc[2], -sc[2], 0], [sc[2], cc[2], 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx * scale
    c = (np.array(image.shape[1:]) - 1) / 2.0
    offset = c - R @ c
    # image is (C, D, H, W): embed the 3x3 spatial transform in a 4x4 matrix
    # with an identity on the channel axis so the channel dim is untouched.
    R4 = np.eye(4)
    R4[1:, 1:] = R
    off4 = np.zeros(4)
    off4[1:] = offset
    image = ndimage.affine_transform(image, R4, offset=off4, order=1,
                                     mode="constant", cval=0.0)
    seg = ndimage.affine_transform(seg, R, offset=offset, order=0,
                                   mode="constant", cval=0)
    return np.ascontiguousarray(image), seg.astype(seg.dtype)


def augment(image: np.ndarray, seg: np.ndarray, cfg: dict):
    """Apply the configured augmentation chain to a (4,D,H,W) image + (D,H,W) mask."""
    a = cfg["augmentation"]
    image = image.astype(np.float32).copy()
    seg = seg.copy()

    image, seg = random_flip(image, seg, a.get("flip_axes", [0, 1, 2]))
    if a.get("rotate90", True):
        image, seg = random_rot90(image, seg)
    image = random_intensity(
        image,
        tuple(a.get("scale_range", [0.9, 1.1])),
        (-abs(a.get("shift_range", [0.1])[0]), abs(a.get("shift_range", [0.1])[-1])),
        tuple(a.get("gamma_range", [0.7, 1.5])),
    )
    if a.get("affine_prob", 0.0) > 0:
        image, seg = random_affine(image, seg, prob=a["affine_prob"])
    if a.get("noise_prob", 0.0) > 0:
        image = random_gaussian_noise(image, a.get("noise_std", 0.1), a.get("noise_prob", 0.15))
    return image, seg
