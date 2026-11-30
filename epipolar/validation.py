from __future__ import annotations

import numpy as np

from ._deps import rpcfast
from .accuracy import signed_statistics
from .bounds import axis_samples
from .coordinates import points_xy
from .curves import residual_statistics
from .dem import localization_ok
from .mapping import RectificationMapping


def closest_points_on_batched_polylines(
    points: np.ndarray,
    curves: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return closest points and distances for N points against N sampled curves."""

    points = points_xy(points)
    curves = np.asarray(curves, dtype=np.float64)
    if curves.ndim != 3 or curves.shape[0] != len(points) or curves.shape[2] != 2:
        raise ValueError("curves must have shape (N, H, 2) matching points")
    closest = np.full_like(points, np.nan)
    best_squared = np.full(len(points), np.inf, dtype=np.float64)
    for index in range(curves.shape[1] - 1):
        start, end = curves[:, index], curves[:, index + 1]
        segment = end - start
        denominator = np.sum(segment * segment, axis=1)
        valid = np.all(np.isfinite(start), axis=1) & np.all(np.isfinite(end), axis=1) & (denominator > 1e-15)
        parameter = np.zeros(len(points), dtype=np.float64)
        parameter[valid] = np.sum((points[valid] - start[valid]) * segment[valid], axis=1) / denominator[valid]
        parameter = np.clip(parameter, 0.0, 1.0)
        candidate = start + parameter[:, None] * segment
        squared = np.sum((points - candidate) ** 2, axis=1)
        improve = valid & np.isfinite(squared) & (squared < best_squared)
        closest[improve] = candidate[improve]
        best_squared[improve] = squared[improve]
    valid = np.isfinite(best_squared)
    distance = np.full(len(points), np.nan, dtype=np.float64)
    distance[valid] = np.sqrt(best_squared[valid])
    return closest, distance, valid


def image_matches_to_rpc_epipolar_validation(
    left_rpc,
    right_rpc,
    mapping: RectificationMapping,
    left_points,
    right_points,
    *,
    height_min: float,
    height_max: float,
    height_samples: int = 21,
) -> dict:
    """Separate pre-existing image/RPC disagreement from rectifier-added error."""

    left_local, right_local = points_xy(left_points), points_xy(right_points)
    if left_local.shape != right_local.shape:
        raise ValueError("left and right image matches must have the same shape")
    heights = np.linspace(height_min, height_max, height_samples, dtype=np.float64)
    count = len(left_local)
    repeated_left = np.repeat(left_local, height_samples, axis=0)
    repeated_rpc = mapping.left_window.local_to_rpc(repeated_left, rpc_is_local=mapping.rpc_is_local)
    repeated_heights = np.tile(heights, count)
    lon, lat, status = rpcfast.localize(
        left_rpc, repeated_rpc[:, 0], repeated_rpc[:, 1], repeated_heights
    )
    lon, lat = np.asarray(lon), np.asarray(lat)
    valid_ground = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
    projected = np.full((count * height_samples, 2), np.nan, dtype=np.float64)
    if np.any(valid_ground):
        rx, ry = rpcfast.project(
            right_rpc, lon[valid_ground], lat[valid_ground], repeated_heights[valid_ground]
        )
        projected[valid_ground] = mapping.right_window.rpc_to_local(
            np.column_stack((rx, ry)), rpc_is_local=mapping.rpc_is_local
        )
    curves = projected.reshape(count, height_samples, 2)
    closest, distance, valid = closest_points_on_batched_polylines(right_local, curves)
    signed_rpc = np.full(count, np.nan, dtype=np.float64)
    signed_rpc[valid] = np.sum(
        (right_local[valid] - closest[valid]) * mapping.right_frame.normal,
        axis=1,
    )
    left_rect = mapping.original_to_rect("left", left_local)
    right_rect = mapping.original_to_rect("right", right_local)
    row_error = left_rect[:, 1] - right_rect[:, 1]
    valid &= np.all(np.isfinite(left_rect), axis=1) & np.all(np.isfinite(right_rect), axis=1)
    algorithm_added = np.full(count, np.nan, dtype=np.float64)
    # A right point displaced by +normal increases v_right, hence row_error
    # should be the negative of the pre-existing signed RPC residual.
    algorithm_added[valid] = row_error[valid] + signed_rpc[valid]
    correlation = (
        float(np.corrcoef(row_error[valid], -signed_rpc[valid])[0, 1])
        if np.count_nonzero(valid) >= 2 else None
    )
    added_stats = signed_statistics(algorithm_added[valid])
    return {
        "definition": "right image point to the RPC epipolar height polyline generated from its left match",
        "height_range_m": [float(height_min), float(height_max)],
        "height_samples": int(height_samples),
        "attempted_matches": int(count),
        "valid_matches": int(np.count_nonzero(valid)),
        "rpc_epipolar_signed_px": signed_statistics(signed_rpc[valid]),
        "rpc_epipolar_distance_px": residual_statistics(distance[valid]),
        "rectified_row_error_px": signed_statistics(row_error[valid]),
        "rectifier_added_row_error_px": added_stats,
        "row_vs_negative_rpc_residual_correlation": correlation,
        "rectifier_status": "pass" if (
            added_stats.get("p95_abs_px", np.inf) <= .02
            and added_stats.get("max_abs_px", np.inf) <= .20
        ) else "reject",
        "interpretation": (
            "rpc_epipolar_distance exists before rectification; rectifier_added_row_error is the residual "
            "introduced by curve fitting, forward inversion and coordinate mapping"
        ),
    }


def vector_statistics(values) -> dict:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {"count": 0}
    return {
        "count": int(data.size),
        "median_px": float(np.median(data)),
        "p95_px": float(np.percentile(data, 95)),
        "max_px": float(np.max(data)),
    }


def mapping_validation(mapping: RectificationMapping, *, step: int = 97, seed: int = 0) -> dict:
    width, height = mapping.output_size
    u = axis_samples(0, width - 1, step)
    v = axis_samples(0, height - 1, step)
    uu, vv = np.meshgrid(u, v)
    rect = np.column_stack((uu.ravel(), vv.ravel()))
    report: dict = {"seed": seed, "grid_step_px": step, "sides": {}}
    determinants = []
    for side in ("left", "right"):
        source = mapping.rect_to_original(side, rect)
        finite = np.all(np.isfinite(source), axis=1)
        recovered = mapping.original_to_rect(side, source)
        errors = np.linalg.norm(recovered - rect, axis=1)
        reverse_source = mapping.rect_to_original(side, recovered)
        reverse_errors = np.linalg.norm(reverse_source - source, axis=1)
        det = mapping.jacobian_determinant(side, rect)
        det = det[np.isfinite(det)]
        determinants.extend(det.tolist())
        report["sides"][side] = {
            "valid_grid_points": int(np.count_nonzero(finite)),
            "rect_source_rect": vector_statistics(errors),
            "source_rect_source": vector_statistics(reverse_errors),
            "jacobian": {
                "count": int(det.size),
                "min": float(np.min(det)) if det.size else None,
                "p01": float(np.percentile(det, 1)) if det.size else None,
                "median": float(np.median(det)) if det.size else None,
                "p99": float(np.percentile(det, 99)) if det.size else None,
                "max": float(np.max(det)) if det.size else None,
                "nonpositive_count": int(np.count_nonzero(det <= 0)),
            },
        }
    determinant_array = np.asarray(determinants)
    report["status"] = "pass" if (
        determinant_array.size
        and np.all(determinant_array > 0)
        and all(report["sides"][s]["rect_source_rect"].get("p95_px", np.inf) <= 0.05 for s in ("left", "right"))
    ) else "reject"
    return report


def independent_rpc_validation(
    left_rpc,
    right_rpc,
    mapping: RectificationMapping,
    *,
    height_min: float,
    height_max: float,
    step: int,
    height_samples: int = 5,
) -> tuple[dict, np.ndarray]:
    left_window, right_window = mapping.left_window, mapping.right_window
    xs = np.arange(step * 0.5, left_window.width - 1, step, dtype=np.float64)
    ys = np.arange(step * 0.5, left_window.height - 1, step, dtype=np.float64)
    left_points = np.asarray([[x, y] for y in ys for x in xs], dtype=np.float64)
    left_rpc_points = left_window.local_to_rpc(left_points, rpc_is_local=mapping.rpc_is_local)
    left_rect = mapping.original_to_rect("left", left_points)
    heights = np.linspace(height_min, height_max, height_samples)
    all_records = []
    per_height = []
    failures = {"left_rpc": 0, "right_outside": 0, "mapping": 0}
    for height in heights:
        hv = np.full(len(left_points), height)
        lon, lat, status = rpcfast.localize(left_rpc, left_rpc_points[:, 0], left_rpc_points[:, 1], hv)
        lon, lat = np.asarray(lon), np.asarray(lat)
        valid = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
        failures["left_rpc"] += int(np.count_nonzero(~valid))
        right_points = np.full_like(left_points, np.nan)
        if np.any(valid):
            rx, ry = rpcfast.project(right_rpc, lon[valid], lat[valid], hv[valid])
            right_points[valid] = right_window.rpc_to_local(
                np.column_stack((rx, ry)), rpc_is_local=mapping.rpc_is_local
            )
        inside = (
            (right_points[:, 0] >= 0) & (right_points[:, 0] <= right_window.width - 1)
            & (right_points[:, 1] >= 0) & (right_points[:, 1] <= right_window.height - 1)
        )
        failures["right_outside"] += int(np.count_nonzero(valid & ~inside))
        valid &= inside
        right_rect = mapping.original_to_rect("right", right_points)
        mapped = np.all(np.isfinite(left_rect), axis=1) & np.all(np.isfinite(right_rect), axis=1)
        failures["mapping"] += int(np.count_nonzero(valid & ~mapped))
        valid &= mapped
        rows = left_rect[valid, 1] - right_rect[valid, 1]
        disparities = left_rect[valid, 0] - right_rect[valid, 0]
        indices = np.flatnonzero(valid)
        records = np.column_stack((
            left_points[indices], right_points[indices], left_rect[indices], right_rect[indices],
            np.full(len(indices), height), rows, disparities,
        ))
        all_records.append(records)
        per_height.append({
            "height_m": float(height), "valid_points": int(len(indices)),
            "row_error": residual_statistics(rows),
            "horizontal_disparity": residual_statistics(disparities),
        })
    records = np.vstack(all_records) if all_records else np.empty((0, 11))
    rows = records[:, 9] if len(records) else np.asarray([])
    disparities = records[:, 10] if len(records) else np.asarray([])
    row_stats = residual_statistics(rows)
    p95, maximum = row_stats.get("p95_abs_px", np.inf), row_stats.get("max_abs_px", np.inf)
    status = "preferred" if p95 <= .1 and maximum <= .2 else "usable" if p95 <= .2 and maximum <= .5 else "reject"
    coverage_x = float(np.ptp(records[:, 0]) / max(left_window.width - 1, 1)) if len(records) else 0.0
    coverage_y = float(np.ptp(records[:, 1]) / max(left_window.height - 1, 1)) if len(records) else 0.0
    return {
        "status": status,
        "attempted_points": int(len(left_points) * len(heights)),
        "valid_points": int(len(records)),
        "height_samples_m": heights.tolist(),
        "row_error": row_stats,
        "horizontal_disparity": residual_statistics(disparities),
        "spatial_coverage": {"x_fraction": coverage_x, "y_fraction": coverage_y},
        "failure_counts": failures,
        "per_height": per_height,
    }, records


def boundary_validation(mapping: RectificationMapping, *, step: int = 32) -> dict:
    results = {}
    width, height = mapping.output_size
    for side in ("left", "right"):
        window = mapping._window(side)
        xs = axis_samples(0, window.width - 1, step)
        ys = axis_samples(0, window.height - 1, step)
        points = np.column_stack((
            np.concatenate((xs, xs, np.zeros_like(ys), np.full_like(ys, window.width - 1))),
            np.concatenate((np.zeros_like(xs), np.full_like(xs, window.height - 1), ys, ys)),
        ))
        uv = mapping.original_to_rect(side, points)
        finite = np.all(np.isfinite(uv), axis=1)
        inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] <= width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1)
        results[side] = {
            "sample_count": int(len(points)), "finite_count": int(np.count_nonzero(finite)),
            "inside_count": int(np.count_nonzero(inside)), "status": "pass" if np.all(inside) else "reject",
        }
    results["status"] = "pass" if all(results[s]["status"] == "pass" for s in ("left", "right")) else "reject"
    return results
