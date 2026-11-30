from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._deps import rpcfast
from .bounds import RigidFrame, axis_samples, common_canvas, orient_direction
from .config import RectificationConfig
from .coordinates import PixelWindow
from .curves import CurveLibrary, fit_parametric_curve, residual_statistics
from .dem import DEMBlock, intersect_dem, localization_ok
from .mapping import RectificationMapping


def tls_direction(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if len(points) < 3:
        raise RuntimeError("TLS direction needs at least three finite points")
    center = np.mean(points, axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    direction = orient_direction(axes[0])
    normal = np.asarray([-direction[1], direction[0]])
    return direction, (points - center) @ normal


@dataclass(frozen=True)
class GeometryDiagnostics:
    center_left: np.ndarray
    center_right: np.ndarray
    center_ground: np.ndarray
    heights: np.ndarray
    left_track: np.ndarray
    right_track: np.ndarray
    left_track_residual: dict
    right_track_residual: dict
    angle_difference_deg: float
    curve_residuals: list[dict]
    fallback_curve_count: int
    canvas: dict


def _project_correspondence(left_rpc, right_rpc, left_window, right_window,
                            rpc_is_local: bool, left_points, heights):
    left_rpc_points = left_window.local_to_rpc(left_points, rpc_is_local=rpc_is_local)
    lon, lat, status = rpcfast.localize(
        left_rpc, left_rpc_points[:, 0], left_rpc_points[:, 1], heights
    )
    lon, lat = np.asarray(lon), np.asarray(lat)
    valid = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
    right_local = np.full_like(left_points, np.nan, dtype=np.float64)
    if np.any(valid):
        rx, ry = rpcfast.project(right_rpc, lon[valid], lat[valid], heights[valid])
        right_rpc_points = np.column_stack((rx, ry))
        right_local[valid] = right_window.rpc_to_local(right_rpc_points, rpc_is_local=rpc_is_local)
    return right_local, valid


def _center_geometry(left_rpc, right_rpc, left_window, right_window, dem,
                     rpc_is_local: bool, config: RectificationConfig):
    center_left = np.asarray([(left_window.width - 1) / 2, (left_window.height - 1) / 2])
    center_left_rpc = left_window.local_to_rpc(center_left, rpc_is_local=rpc_is_local)
    ground, _ = intersect_dem(left_rpc, dem, center_left_rpc)
    if not np.all(np.isfinite(ground[0])):
        raise RuntimeError("center left ray does not intersect DEM/RPC fallback")
    rx, ry = rpcfast.project(right_rpc, ground[0, 0], ground[0, 1], ground[0, 2])
    center_right = right_window.rpc_to_local([[rx, ry]], rpc_is_local=rpc_is_local)[0]
    if not (-0.5 <= center_right[0] <= right_window.width - 0.5 and
            -0.5 <= center_right[1] <= right_window.height - 0.5):
        raise RuntimeError(f"center correspondence lies outside right crop: {center_right}")
    valid_h = dem.valid_values()
    h_min = float(np.min(valid_h) - config.height_margin_m)
    h_max = float(np.max(valid_h) + config.height_margin_m)
    heights = np.linspace(h_min, h_max, config.center_height_samples)
    repeated_left = np.repeat(center_left[None, :], len(heights), axis=0)
    right_track, valid_r = _project_correspondence(
        left_rpc, right_rpc, left_window, right_window, rpc_is_local, repeated_left, heights
    )
    center_right_rpc = right_window.local_to_rpc(center_right, rpc_is_local=rpc_is_local)
    repeated_right_rpc = np.repeat(center_right_rpc, len(heights), axis=0)
    lon, lat, status = rpcfast.localize(
        right_rpc, repeated_right_rpc[:, 0], repeated_right_rpc[:, 1], heights
    )
    valid_l = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
    left_track = np.full_like(right_track, np.nan)
    if np.any(valid_l):
        lx, ly = rpcfast.project(left_rpc, np.asarray(lon)[valid_l], np.asarray(lat)[valid_l], heights[valid_l])
        left_track[valid_l] = left_window.rpc_to_local(np.column_stack((lx, ly)), rpc_is_local=rpc_is_local)
    d_left, residual_left = tls_direction(left_track)
    d_right, residual_right = tls_direction(right_track)
    n_left, n_right = np.asarray([-d_left[1], d_left[0]]), np.asarray([-d_right[1], d_right[0]])
    # Determine the cross-track sign from DEM correspondences around the center.
    offsets = np.asarray([[-.25, -.25], [.25, -.25], [-.25, .25], [.25, .25], [0, 0]])
    sample_left = center_left + offsets * np.asarray([left_window.width, left_window.height])
    sample_rpc = left_window.local_to_rpc(sample_left, rpc_is_local=rpc_is_local)
    sample_ground, _ = intersect_dem(left_rpc, dem, sample_rpc)
    sample_right = np.full_like(sample_left, np.nan)
    finite = np.all(np.isfinite(sample_ground), axis=1)
    if np.any(finite):
        sx, sy = rpcfast.project(right_rpc, sample_ground[finite, 0], sample_ground[finite, 1], sample_ground[finite, 2])
        sample_right[finite] = right_window.rpc_to_local(np.column_stack((sx, sy)), rpc_is_local=rpc_is_local)
    finite &= np.all(np.isfinite(sample_right), axis=1)
    if np.count_nonzero(finite) >= 3:
        lv = sample_left[finite] @ n_left
        rv = sample_right[finite] @ n_right
        if np.corrcoef(lv, rv)[0, 1] < 0:
            d_right, n_right = -d_right, -n_right
    left_frame = RigidFrame(d_left, n_left, np.zeros(2))
    right_frame0 = RigidFrame(d_right, n_right, np.zeros(2))
    aligned_left = left_frame.source_to_aligned(center_left)[0]
    aligned_right = right_frame0.source_to_aligned(center_right)[0]
    right_frame = right_frame0.shifted(aligned_left - aligned_right)
    angle = float(np.degrees(np.arccos(np.clip(abs(d_left @ d_right), 0, 1))))
    return (center_left, center_right, ground[0], heights, h_min, h_max,
            left_track, right_track, residual_left, residual_right,
            left_frame, right_frame, angle)


def _rigid_coefficients(frame: RigidFrame, canvas_min, anchors, u_center, u_scale):
    result = np.zeros((len(anchors), 2, 3), dtype=np.float64)
    for index, v in enumerate(anchors):
        aligned_center = np.asarray([u_center, v]) + canvas_min
        result[index, :, 0] = frame.aligned_to_source(aligned_center)[0]
        result[index, :, 1] = frame.direction * u_scale
    return result


def build_mapping(
    left_rpc,
    right_rpc,
    left_window: PixelWindow,
    right_window: PixelWindow,
    dem: DEMBlock,
    *,
    rpc_is_local: bool,
    config: RectificationConfig,
) -> tuple[RectificationMapping, GeometryDiagnostics]:
    (center_left, center_right, center_ground, heights, h_min, h_max,
     left_track, right_track, residual_left, residual_right,
     left_frame, right_frame, angle) = _center_geometry(
        left_rpc, right_rpc, left_window, right_window, dem, rpc_is_local, config
    )
    canvas = common_canvas(left_window, right_window, left_frame, right_frame, config.output_padding_px)
    anchors = axis_samples(0.0, float(canvas.height - 1), float(config.curve_step_px))
    u_center = (canvas.width - 1) / 2
    u_scale = max((canvas.width - 1) / 2, 1.0)
    left_coeff = _rigid_coefficients(left_frame, canvas.min_uv, anchors, u_center, u_scale)
    right_fallback_coeff = _rigid_coefficients(right_frame, canvas.min_uv, anchors, u_center, u_scale)
    right_coeff = right_fallback_coeff.copy()
    fallback = np.ones(len(anchors), dtype=bool)
    fit_records: list[dict] = []
    height_values = np.linspace(h_min, h_max, config.curve_height_samples)
    all_u = axis_samples(0.0, float(canvas.width - 1), float(config.along_curve_sample_step_px))
    for index, anchor in enumerate(anchors):
        left_source = left_frame.aligned_to_source(
            np.column_stack((all_u + canvas.min_uv[0], np.full(len(all_u), anchor + canvas.min_uv[1])))
        )
        inside = (
            (left_source[:, 0] >= -0.25) & (left_source[:, 0] <= left_window.width - 0.75)
            & (left_source[:, 1] >= -0.25) & (left_source[:, 1] <= left_window.height - 0.75)
        )
        left_source = left_source[inside]
        if len(left_source) < 3:
            fit_records.append({"anchor_v": float(anchor), "status": "fallback_no_left_intersection", "count": 0})
            continue
        repeated = np.repeat(left_source, len(height_values), axis=0)
        repeated_h = np.tile(height_values, len(left_source))
        right_source, valid = _project_correspondence(
            left_rpc, right_rpc, left_window, right_window, rpc_is_local, repeated, repeated_h
        )
        valid &= np.all(np.isfinite(right_source), axis=1)
        valid &= (
            (right_source[:, 0] >= -256) & (right_source[:, 0] <= right_window.width + 255)
            & (right_source[:, 1] >= -256) & (right_source[:, 1] <= right_window.height + 255)
        )
        if np.count_nonzero(valid) < config.curve_degree + 1:
            fit_records.append({"anchor_v": float(anchor), "status": "fallback_insufficient_rpc", "count": int(np.count_nonzero(valid))})
            continue
        right_u = right_frame.source_to_aligned(right_source[valid])[:, 0] - canvas.min_uv[0]
        try:
            coeff, errors = fit_parametric_curve(
                right_u, right_source[valid], u_center=u_center, u_scale=u_scale,
                degree=config.curve_degree,
            )
        except ValueError:
            fit_records.append({"anchor_v": float(anchor), "status": "fallback_fit_failure", "count": int(np.count_nonzero(valid))})
            continue
        stats = residual_statistics(errors)
        # A failed fit remains explicit fallback; release validation decides whether it is acceptable.
        accepted = stats.get("p95_abs_px", np.inf) <= config.fit_p95_abs_px and stats.get("max_abs_px", np.inf) <= config.fit_max_abs_px
        if accepted:
            right_coeff[index] = coeff
            fallback[index] = False
        fit_records.append({"anchor_v": float(anchor), "status": "fit" if accepted else "fallback_residual", **stats})
    left_library = CurveLibrary(anchors, left_coeff, u_center, u_scale, 0, canvas.width - 1, np.zeros(len(anchors), bool))
    right_library = CurveLibrary(anchors, right_coeff, u_center, u_scale, 0, canvas.width - 1, fallback)
    mapping = RectificationMapping(
        left_library, right_library, left_frame, right_frame, canvas.min_uv,
        (canvas.width, canvas.height), left_window, right_window, rpc_is_local,
    )
    diagnostics = GeometryDiagnostics(
        center_left, center_right, center_ground, heights, left_track, right_track,
        residual_statistics(residual_left), residual_statistics(residual_right), angle,
        fit_records, int(np.count_nonzero(fallback)),
        {"min_uv": canvas.min_uv.tolist(), "max_uv": canvas.max_uv.tolist(),
         "width": canvas.width, "height": canvas.height},
    )
    return mapping, diagnostics

