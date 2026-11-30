from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def _finite_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _threshold_key(threshold: float) -> str:
    text = f"{threshold:g}".replace(".", "p")
    return f"within_{text}m_rate"


def error_statistics(errors: np.ndarray, thresholds: Iterable[float]) -> dict[str, Any]:
    values = np.asarray(errors, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        result: dict[str, Any] = {"count": 0}
        for name in (
            "signed_mean_m", "signed_median_m", "rmse_m", "mae_m", "std_m",
            "centered_rmse_m", "mad_m", "nmad_m", "median_absolute_error_m",
            "signed_min_m", "signed_max_m", "signed_p01_m", "signed_p05_m",
            "signed_p25_m", "signed_p75_m", "signed_p95_m", "signed_p99_m",
            "abs_p50_m", "abs_p68_27_m", "abs_p90_m", "abs_p95_m",
        ):
            result[name] = None
        for threshold in thresholds:
            result[_threshold_key(threshold)] = None
        return result

    absolute = np.abs(values)
    mean = float(np.mean(values))
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    signed_quantiles = np.percentile(values, [1, 5, 25, 75, 95, 99])
    abs_quantiles = np.percentile(absolute, [50, 68.27, 90, 95])
    result = {
        "count": int(values.size),
        "signed_mean_m": mean,
        "signed_median_m": median,
        "rmse_m": float(np.sqrt(np.mean(values ** 2))),
        "mae_m": float(np.mean(absolute)),
        "std_m": float(np.std(values)),
        "centered_rmse_m": float(np.sqrt(np.mean((values - mean) ** 2))),
        "mad_m": mad,
        "nmad_m": 1.4826 * mad,
        "median_absolute_error_m": float(np.median(absolute)),
        "signed_min_m": float(np.min(values)),
        "signed_max_m": float(np.max(values)),
        "signed_p01_m": float(signed_quantiles[0]),
        "signed_p05_m": float(signed_quantiles[1]),
        "signed_p25_m": float(signed_quantiles[2]),
        "signed_p75_m": float(signed_quantiles[3]),
        "signed_p95_m": float(signed_quantiles[4]),
        "signed_p99_m": float(signed_quantiles[5]),
        "abs_p50_m": float(abs_quantiles[0]),
        "abs_p68_27_m": float(abs_quantiles[1]),
        "abs_p90_m": float(abs_quantiles[2]),
        "abs_p95_m": float(abs_quantiles[3]),
    }
    for threshold in thresholds:
        result[_threshold_key(threshold)] = float(np.mean(absolute < threshold))
    return result


def gross_error_filter(
    difference: np.ndarray,
    overlap_mask: np.ndarray,
    *,
    multiplier: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    initial = np.asarray(difference, dtype=np.float64)[overlap_mask]
    if not initial.size:
        raise ValueError("no valid vegetation overlap remains before gross-error filtering")
    median = float(np.median(initial))
    initial_centered_rmse = float(np.sqrt(np.mean((initial - median) ** 2)))
    half_width = multiplier * initial_centered_rmse
    if half_width == 0:
        retained = overlap_mask & np.isclose(difference, median, rtol=0.0, atol=1e-12)
    else:
        retained = overlap_mask & (difference >= median - half_width) & (difference <= median + half_width)
    retained_count = int(np.count_nonzero(retained))
    overlap_count = int(np.count_nonzero(overlap_mask))
    return retained, {
        "definition": "initial median +/- multiplier * initial median-centered RMSE",
        "multiplier": float(multiplier),
        "prefilter_signed_median_m": median,
        "prefilter_median_centered_rmse_m": initial_centered_rmse,
        "lower_bound_m": median - half_width,
        "upper_bound_m": median + half_width,
        "overlap_count_pre_filter": overlap_count,
        "retained_count_post_filter": retained_count,
        "rejected_count": overlap_count - retained_count,
        "rejection_rate": float(1.0 - retained_count / overlap_count),
    }


def height_bin_rows(
    *,
    chm: np.ndarray,
    edges: tuple[float, ...],
    eligible_reference: np.ndarray,
    overlap: np.ndarray,
    retained: np.ndarray,
    difference: np.ndarray,
    completeness_threshold_m: float,
    accuracy_thresholds_m: tuple[float, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, lower in enumerate(edges):
        upper = edges[index + 1] if index + 1 < len(edges) else None
        height_mask = chm >= lower
        if upper is not None:
            height_mask &= chm < upper
        reference_mask = eligible_reference & height_mask
        overlap_bin = overlap & height_mask
        retained_bin = retained & height_mask
        reference_count = int(np.count_nonzero(reference_mask))
        overlap_count = int(np.count_nonzero(overlap_bin))
        retained_count = int(np.count_nonzero(retained_bin))
        completeness_count = int(np.count_nonzero(
            overlap_bin & (np.abs(difference) < completeness_threshold_m)
        ))
        row: dict[str, Any] = {
            "height_label": f"[{lower:g}, {upper:g})" if upper is not None else f"[{lower:g}, +inf)",
            "height_min_m_inclusive": float(lower),
            "height_max_m_exclusive": float(upper) if upper is not None else None,
            "reference_vegetation_count": reference_count,
            "overlap_count_pre_filter": overlap_count,
            "retained_count_post_filter": retained_count,
            "coverage": float(overlap_count / reference_count) if reference_count else None,
            "completeness_abs_error_lt_threshold": (
                float(completeness_count / reference_count) if reference_count else None
            ),
            "completeness_count": completeness_count,
            "completeness_threshold_m": float(completeness_threshold_m),
        }
        row.update(error_statistics(difference[retained_bin], accuracy_thresholds_m))
        rows.append(row)
    return rows

