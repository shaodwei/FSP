"""Radiometric normalization helpers for MGM stereo inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NormalizationInfo:
    """Parameters of a fitted non-clipping linear normalization."""

    source_low: float
    source_high: float
    target_low: float
    target_high: float
    scale: float
    offset: float


def normalize_stereo_pair(
    left: np.ndarray,
    right: np.ndarray,
    left_valid: np.ndarray | None = None,
    right_valid: np.ndarray | None = None,
    *,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
    target_low: float = 0.0,
    target_high: float = 255.0,
) -> tuple[np.ndarray, np.ndarray, NormalizationInfo]:
    """Jointly normalize a stereo pair without discarding tail information.

    The two percentile values only define the common affine transform. Values
    below ``low_percentile`` remain below ``target_low`` and values above
    ``high_percentile`` remain above ``target_high``; nothing is clipped.

    Validity masks should be ``True`` where a pixel is usable. Non-finite and
    masked pixels are excluded from percentile estimation and returned as NaN.
    The returned images are float32 and use exactly the same transform, which
    preserves the radiometric relationship between the stereo images.
    """

    left_array = np.asarray(left)
    right_array = np.asarray(right)

    if left_array.shape != right_array.shape:
        raise ValueError(
            f"left/right shapes differ: {left_array.shape} != {right_array.shape}"
        )
    if not 0.0 <= low_percentile < high_percentile <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    if not target_high > target_low:
        raise ValueError("target_high must be greater than target_low")

    left_is_valid = np.isfinite(left_array)
    right_is_valid = np.isfinite(right_array)

    if left_valid is not None:
        left_mask = np.asarray(left_valid, dtype=bool)
        if left_mask.shape != left_array.shape:
            raise ValueError("left_valid must have the same shape as left")
        left_is_valid &= left_mask

    if right_valid is not None:
        right_mask = np.asarray(right_valid, dtype=bool)
        if right_mask.shape != right_array.shape:
            raise ValueError("right_valid must have the same shape as right")
        right_is_valid &= right_mask

    if not left_is_valid.any() or not right_is_valid.any():
        raise ValueError("both images must contain at least one valid pixel")

    # Fit one transform to the combined stereo data. float64 is used while
    # fitting/applying the transform to minimize rounding before the final
    # float32 conversion expected by MGM.
    joint_values = np.concatenate(
        (
            left_array[left_is_valid].astype(np.float64, copy=False),
            right_array[right_is_valid].astype(np.float64, copy=False),
        )
    )
    source_low, source_high = np.percentile(
        joint_values, (low_percentile, high_percentile)
    )
    if not source_high > source_low:
        raise ValueError("the selected percentile interval has zero width")

    scale = (target_high - target_low) / (source_high - source_low)
    offset = target_low - source_low * scale

    left_output = np.full(left_array.shape, np.nan, dtype=np.float32)
    right_output = np.full(right_array.shape, np.nan, dtype=np.float32)
    left_output[left_is_valid] = (
        left_array[left_is_valid].astype(np.float64, copy=False) * scale + offset
    ).astype(np.float32)
    right_output[right_is_valid] = (
        right_array[right_is_valid].astype(np.float64, copy=False) * scale + offset
    ).astype(np.float32)

    info = NormalizationInfo(
        source_low=float(source_low),
        source_high=float(source_high),
        target_low=float(target_low),
        target_high=float(target_high),
        scale=float(scale),
        offset=float(offset),
    )
    return left_output, right_output, info

