"""Standard CT preprocessing: HU windowing, isotropic resampling, patch cropping."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from .volume import Volume

AIR_HU = -1024
# Common lung window used by most nodule papers.
LUNG_WINDOW = (-1000.0, 400.0)


def window_hu(array: np.ndarray, low: float = LUNG_WINDOW[0], high: float = LUNG_WINDOW[1]) -> np.ndarray:
    """Clip to ``[low, high]`` HU and rescale to ``[0, 1]`` as float32."""
    if high <= low:
        raise ValueError("high must be greater than low")
    out = np.clip(array.astype(np.float32), low, high)
    return (out - low) / (high - low)


def resample(volume: Volume, new_spacing: float | Sequence[float] = 1.0, order: int = 1) -> Volume:
    """Resample to a new voxel spacing in mm (``1.0`` = 1 mm isotropic).

    The output spacing is adjusted slightly so the physical extent is preserved
    exactly with a whole number of voxels. The origin (centre of voxel 0) is kept.
    """
    target = np.broadcast_to(np.asarray(new_spacing, dtype=float), (3,))
    if np.any(target <= 0):
        raise ValueError("new_spacing must be positive")
    old = np.asarray(volume.spacing)
    shape = np.asarray(volume.shape)
    new_shape = np.maximum(np.round(shape * old / target), 1).astype(int)
    zoom = new_shape / shape
    arr = ndimage.zoom(volume.array.astype(np.float32), zoom, order=order, mode="nearest", grid_mode=True)
    if np.issubdtype(volume.array.dtype, np.integer):
        arr = np.round(arr).astype(volume.array.dtype)
    return Volume(arr, tuple(old * shape / new_shape), volume.origin, volume.direction)


def crop_patch(
    array: np.ndarray,
    center_zyx: Sequence[float],
    size_zyx: int | Sequence[int],
    pad_value: float = AIR_HU,
) -> np.ndarray:
    """Cut a box of ``size_zyx`` voxels centred on ``center_zyx``.

    Parts of the box outside the scan are filled with ``pad_value`` (air by
    default), so nodules near the edge still give full-size patches.
    """
    size = np.broadcast_to(np.asarray(size_zyx, dtype=int), (3,))
    if np.any(size <= 0):
        raise ValueError("patch size must be positive")
    center = np.round(np.asarray(center_zyx, dtype=float)).astype(int)
    start = center - size // 2
    out = np.full(tuple(size), pad_value, dtype=array.dtype)

    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + size, array.shape)
    if np.any(src_hi <= src_lo):
        return out  # box is completely outside the scan
    dst_lo = src_lo - start
    dst_hi = dst_lo + (src_hi - src_lo)
    out[tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi, strict=False))] = array[
        tuple(slice(a, b) for a, b in zip(src_lo, src_hi, strict=False))
    ]
    return out


def _as_rng(seed: int | np.random.Generator | None = None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def random_flip(
    patch: np.ndarray,
    p: float = 0.5,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly flip a 3D patch along each axis (z, y, x).

    ``seed`` may be an int or a ``numpy.random.Generator`` for reproducibility.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    rng = _as_rng(seed)
    out = np.asarray(patch)
    for axis in range(out.ndim):
        if rng.random() < p:
            out = np.flip(out, axis=axis)
    return np.array(out, copy=False)


def random_rotate90_axial(
    patch: np.ndarray,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly rotate a 3D patch by 0/90/180/270 degrees in the axial (y, x) plane.

    The patch shape is preserved. ``seed`` may be an int or a
    ``numpy.random.Generator`` for reproducibility.
    """
    rng = _as_rng(seed)
    k = int(rng.integers(0, 4))
    if k == 0:
        return np.array(patch, copy=True)
    return np.rot90(patch, k=k, axes=(1, 2)).copy()


def random_intensity_shift_scale(
    patch: np.ndarray,
    shift_limit: float = 0.1,
    scale_limit: float = 0.1,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a small random intensity shift and scale.

    Intended for patches after ``window_hu`` (float values in [0, 1]). Output is
    clipped back to [0, 1] and returned as float32. ``seed`` may be an int or a
    ``numpy.random.Generator`` for reproducibility.
    """
    if shift_limit < 0 or scale_limit < 0:
        raise ValueError("shift_limit and scale_limit must be non-negative")
    rng = _as_rng(seed)
    shift = float(rng.uniform(-shift_limit, shift_limit))
    scale = float(rng.uniform(1.0 - scale_limit, 1.0 + scale_limit))
    out = np.asarray(patch, dtype=np.float32) * scale + shift
    return np.clip(out, 0.0, 1.0, dtype=np.float32)
