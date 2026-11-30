from __future__ import annotations

import numpy as np


def signed_statistics(values) -> dict:
    """Statistics that preserve a systematic signed pixel bias."""

    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {"count": 0}
    absolute = np.abs(data)
    return {
        "count": int(data.size),
        "mean_px": float(np.mean(data)),
        "median_px": float(np.median(data)),
        "rmse_px": float(np.sqrt(np.mean(data * data))),
        "median_abs_px": float(np.median(absolute)),
        "p95_abs_px": float(np.percentile(absolute, 95)),
        "max_abs_px": float(np.max(absolute)),
    }


def point_to_right_epipolar_line_error(
    fundamental: np.ndarray,
    left_xy,
    right_xy,
) -> np.ndarray:
    """Perpendicular distance from a right point to ``F @ left`` in pixels."""

    f = np.asarray(fundamental, dtype=np.float64)
    left = np.asarray(left_xy, dtype=np.float64)
    right = np.asarray(right_xy, dtype=np.float64)
    if f.shape != (3, 3):
        raise ValueError("fundamental must have shape (3, 3)")
    if left.ndim != 2 or left.shape[1] != 2 or right.shape != left.shape:
        raise ValueError("left_xy and right_xy must have matching shape (N, 2)")
    line_x = f[0, 0] * left[:, 0] + f[0, 1] * left[:, 1] + f[0, 2]
    line_y = f[1, 0] * left[:, 0] + f[1, 1] * left[:, 1] + f[1, 2]
    line_z = f[2, 0] * left[:, 0] + f[2, 1] * left[:, 1] + f[2, 2]
    numerator = np.abs(right[:, 0] * line_x + right[:, 1] * line_y + line_z)
    return numerator / np.maximum(np.hypot(line_x, line_y), 1e-15)


def row_error_decomposition(row_error) -> dict:
    """Separate image/RPC bias from the remaining spatially varying residual."""

    values = np.asarray(row_error, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"raw": {"count": 0}, "systematic_bias_px": None, "bias_removed": {"count": 0}}
    bias = float(np.median(values))
    return {
        "raw": signed_statistics(values),
        "systematic_bias_px": bias,
        "bias_removed": signed_statistics(values - bias),
        "note": (
            "bias_removed is diagnostic only; it is not applied to the RPC rectification model "
            "or to output pixels"
        ),
    }

