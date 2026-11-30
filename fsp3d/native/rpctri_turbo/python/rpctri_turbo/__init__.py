"""RPC forward intersection backed by the native rpctri_turbo core.

Drop-in replacement for the rpctri / rpc_tri Python API: same option names,
same result fields, same status and flag semantics.

The wrapper deliberately does almost nothing. Arrays are handed to C++ as they
are -- the native layer reads NumPy buffers in place (any point stride is fine,
so ``observations[:, 0]`` needs no copy) and writes the result arrays directly
from the worker threads.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np

from . import _native

__all__ = [
    "MultiOptions",
    "SolverOptions",
    "TriangulationResult",
    "triangulate_pair",
    "triangulate_multi",
    "active_kernel",
    "max_threads",
]


@dataclass(frozen=True)
class SolverOptions:
    max_iter: int = 25
    min_iter: int = 2
    reproj_tol_px: float = 1.0
    step_tol_m: float = 1e-3
    relative_cost_tol: float = 1e-8
    initial_damping: float = 1e-3
    damping_up: float = 10.0
    damping_down: float = 0.3
    max_trial_steps: int = 8
    max_horizontal_step_m: float = 1000.0
    max_vertical_step_m: float = 1000.0
    singularity_rcond: float = 1e-12
    max_condition: float = 1e8
    weak_condition: float = 1e3
    parallel: bool = True
    thread_count: int = 0


@dataclass(frozen=True)
class MultiOptions(SolverOptions):
    loss: str = "huber"
    huber_delta_px: float = 2.0
    min_views: int = 2


@dataclass(frozen=True)
class TriangulationResult:
    xyz: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    reprojection_rmse: np.ndarray
    max_residual: np.ndarray
    condition: np.ndarray
    n_views: np.ndarray
    flags: np.ndarray


def active_kernel() -> str:
    """"avx" when the vector kernel was selected, otherwise "baseline"."""
    return _native.active_kernel()


def max_threads() -> int:
    return _native.max_threads()


def _camera_arrays(rpc):
    try:
        coefficients = np.asarray(rpc.to_flat_array(), dtype=np.float64)
        domain = np.asarray(
            [rpc.valid_lon_range[0], rpc.valid_lon_range[1],
             rpc.valid_lat_range[0], rpc.valid_lat_range[1],
             rpc.valid_h_range[0], rpc.valid_h_range[1]],
            dtype=np.float64,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise TypeError(
            "rpc must provide public to_flat_array() and valid coordinate ranges"
        ) from exc
    if coefficients.shape != (90,) or domain.shape != (6,):
        raise ValueError("RPC must convert to 90 coefficients and 6 domain values")
    return coefficients, domain


def _leading(values, tail, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim < len(tail) or array.shape[-len(tail):] != tail:
        raise ValueError(f"{name} must have shape (..., {', '.join(map(str, tail))})")
    leading = array.shape[:-len(tail)]
    return array.reshape((-1,) + tail), leading


def _match(values, leading, tail, name, dtype=np.float64):
    if values is None:
        return None
    array = np.asarray(values, dtype=dtype)
    try:
        expanded = np.broadcast_to(array, leading + tail)
    except ValueError as exc:
        raise ValueError(f"{name} must broadcast to shape {leading + tail}") from exc
    # broadcast_to can produce zero strides; the native layer needs a real
    # per-point stride, so only materialise when broadcasting actually happened.
    if expanded.shape != array.shape:
        expanded = np.ascontiguousarray(expanded)
    return expanded.reshape((-1,) + tail)


_OPTION_NAMES = {
    SolverOptions: tuple(field.name for field in fields(SolverOptions)),
    MultiOptions: tuple(field.name for field in fields(MultiOptions)),
}


def _options_dict(options, required=None):
    if options is None:
        return {}
    if required is not None and not isinstance(options, required):
        raise TypeError(f"options must be {required.__name__}")
    if not isinstance(options, SolverOptions):
        raise TypeError("options must be SolverOptions or MultiOptions")
    names = _OPTION_NAMES.get(type(options))
    if names is None:
        names = tuple(field.name for field in fields(options))
        _OPTION_NAMES[type(options)] = names
    return {name: getattr(options, name) for name in names}


def _initial_from_rpc_offsets(rpcs: Sequence, observations: np.ndarray) -> np.ndarray:
    try:
        import rpcfast
    except ImportError as exc:
        raise RuntimeError(
            "initial is required unless public rpcfast.localize is installed"
        ) from exc
    heights = np.asarray([float(rpc.height_off) for rpc in rpcs], dtype=np.float64)
    h0 = float(np.median(heights))
    count = observations.shape[0]
    initial = np.full((count, 3), np.nan, dtype=np.float64)
    unresolved = np.ones(count, dtype=bool)
    for view, rpc in enumerate(rpcs):
        valid = unresolved & np.all(np.isfinite(observations[:, view]), axis=1)
        indices = np.flatnonzero(valid)
        if indices.size == 0:
            continue
        xy = observations[indices, view]
        h = np.full(indices.size, h0, dtype=np.float64)
        lon, lat, status = rpcfast.localize(rpc, xy[:, 0], xy[:, 1], h)
        lon = np.asarray(lon)
        lat = np.asarray(lat)
        ok = (np.asarray(status) == 0) & np.isfinite(lon) & np.isfinite(lat)
        selected = indices[ok]
        initial[selected, 0] = lon[ok]
        initial[selected, 1] = lat[ok]
        initial[selected, 2] = h0
        unresolved[selected] = False
    if np.any(unresolved):
        raise RuntimeError(
            "rpcfast.localize failed for one or more points; pass initial explicitly"
        )
    return initial


def _make_result(raw, leading):
    return TriangulationResult(
        xyz=raw["xyz"].reshape(leading + (3,)),
        status=raw["status"].reshape(leading),
        iterations=raw["iterations"].reshape(leading),
        reprojection_rmse=raw["reprojection_rmse"].reshape(leading),
        max_residual=raw["max_residual"].reshape(leading),
        condition=raw["condition"].reshape(leading),
        n_views=raw["n_views"].reshape(leading),
        flags=raw["flags"].reshape(leading),
    )


def triangulate_pair(rpc_left, rpc_right, xy_left, xy_right, *, initial=None,
                     weights=None, height_bounds=None, options=None):
    left, leading = _leading(xy_left, (2,), "xy_left")
    right, right_leading = _leading(xy_right, (2,), "xy_right")
    if leading != right_leading:
        raise ValueError("xy_left and xy_right must have identical leading shapes")
    left_coefficients, left_domain = _camera_arrays(rpc_left)
    right_coefficients, right_domain = _camera_arrays(rpc_right)
    if initial is None:
        initial_values = _initial_from_rpc_offsets(
            (rpc_left, rpc_right), np.stack((left, right), axis=1)
        )
    else:
        initial_values = _match(initial, leading, (3,), "initial")
    raw = _native.triangulate_pair(
        left_coefficients, left_domain, right_coefficients, right_domain,
        left, right, initial_values,
        _match(weights, leading, (2,), "weights"),
        _match(height_bounds, leading, (2,), "height_bounds"),
        _options_dict(options),
    )
    return _make_result(raw, leading)


def triangulate_multi(rpcs: Sequence, observations, *, mask=None, initial=None,
                      weights=None, height_bounds=None, options=None):
    rpcs = tuple(rpcs)
    if len(rpcs) < 2:
        raise ValueError("at least two RPC cameras are required")
    obs, leading = _leading(observations, (len(rpcs), 2), "observations")
    camera_values = [_camera_arrays(rpc) for rpc in rpcs]
    coefficients = np.stack([value[0] for value in camera_values])
    domains = np.stack([value[1] for value in camera_values])
    # mask=None is resolved natively: every view with a finite observation takes
    # part, without building an intermediate NumPy mask.
    mask_values = _match(mask, leading, (len(rpcs),), "mask", np.uint8)
    if initial is None:
        initial_values = _initial_from_rpc_offsets(rpcs, obs)
    else:
        initial_values = _match(initial, leading, (3,), "initial")
    option_values = options if options is not None else MultiOptions()
    raw = _native.triangulate_multi(
        coefficients, domains, obs, mask_values, initial_values,
        _match(weights, leading, (len(rpcs),), "weights"),
        _match(height_bounds, leading, (2,), "height_bounds"),
        _options_dict(option_values, MultiOptions),
    )
    return _make_result(raw, leading)
