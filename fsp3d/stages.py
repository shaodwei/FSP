"""The five numerical transformations, as in-memory functions.

Each function takes arrays and returns arrays. None of them reads the output of
another from disk, and none of them decides where anything is stored: that is
`pipeline`'s job. MGM alone materializes temporary input files because it is a
separate executable; DL inference stays in memory.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from . import cores
from .curves import RowCurves, identity_rect_affine
from .matching import (DEFAULT_MATCH_TIMEOUT_SECONDS, Match, MatchRequest,
                       mgm_input_array, mgm_invocation, run_backend)
from .rectification_resample import install_large_raster_resample

HEIGHT_MARGIN_M = 80.0
MAX_REPROJECTION_RMSE_PX = 1.0
_TRANSFORMERS = threading.local()


# --------------------------------------------------------------------------- #
# Raster IO
# --------------------------------------------------------------------------- #

def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read(1)


def write_raster(path: Path, array: np.ndarray, *, nodata=None, crs=None,
                 transform=None, compress: str | None = "deflate") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": array.shape[0], "width": array.shape[1],
               "count": 1, "dtype": array.dtype, "tiled": True,
               "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER"}
    if compress:
        profile["compress"] = compress
    if nodata is not None:
        profile["nodata"] = nodata
    if crs is not None:
        profile["crs"] = crs
    if transform is not None:
        profile["transform"] = transform
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(array, 1)
    return path


# --------------------------------------------------------------------------- #
# Rectification
# --------------------------------------------------------------------------- #

EPIPOLAR_FILES = ("left_rect.tif", "right_rect.tif", "left_valid_mask.tif",
                  "right_valid_mask.tif", "curve_parameters.npz",
                  "rectification_model.json")
GATES = ("mapping", "boundary", "rpc_holdout", "raster_integrity")


@dataclass(frozen=True)
class Epipolar:
    left: np.ndarray
    right: np.ndarray
    left_valid: np.ndarray
    right_valid: np.ndarray
    mapping: object
    validation: dict
    reused: bool


def _accepted(report: dict) -> bool:
    return (report["status"] == "pass"
            and report["mapping"]["status"] == "pass"
            and report["boundary"]["status"] == "pass"
            and report["rpc_holdout"]["status"] != "reject"
            and report["raster_integrity"]["status"] == "pass")


def rectify(*, left_image: Path, right_image: Path, left_rpc: Path, right_rpc: Path,
            directory: Path, rectifier_source: Path, reuse: bool = True) -> Epipolar:
    """Rectify a pair into `directory`, reusing a complete previous result."""
    module = cores.rectifier(rectifier_source)
    install_large_raster_resample(module)
    complete = reuse and all((directory / name).is_file() for name in EPIPOLAR_FILES)
    if not complete:
        if directory.exists():
            shutil.rmtree(directory)
        workspace = directory.parent / f".{directory.name}.staging"
        shutil.rmtree(workspace, ignore_errors=True)
        workspace.mkdir(parents=True)
        try:
            for source, name in ((left_image, "left.tif"), (right_image, "right.tif"),
                                 (left_rpc, "left_rpc.txt"), (right_rpc, "right_rpc.txt")):
                try:
                    os.link(source, workspace / name)
                except OSError:
                    shutil.copy2(source, workspace / name)
            result = module.rectify_pair(
                workspace, directory,
                config=module.RectificationConfig(height_margin_m=HEIGHT_MARGIN_M),
            )
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
        if not _accepted(result.report):
            raise RuntimeError("rectification acceptance gate failed")
        mapping = result.mapping
        validation = {gate: result.report[gate]["status"] for gate in GATES}
    else:
        # A reused pair still reports the gates it passed, read back from the
        # model the rectifier wrote beside the rasters.
        mapping = module.load_mapping(directory / "curve_parameters.npz")
        model = json.loads((directory / "rectification_model.json").read_text("utf-8"))
        validation = model["validation_summary"]

    return Epipolar(
        left=read_raster(directory / "left_rect.tif"),
        right=read_raster(directory / "right_rect.tif"),
        left_valid=read_raster(directory / "left_valid_mask.tif").astype(bool),
        right_valid=read_raster(directory / "right_valid_mask.tif").astype(bool),
        mapping=mapping, validation=validation, reused=complete,
    )


# --------------------------------------------------------------------------- #
# Radiometric normalization
# --------------------------------------------------------------------------- #

def normalize(epipolar: Epipolar, root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """One non-clipping affine transform fitted jointly on both valid images."""
    left, right, info = cores.normalizer(root).normalize_stereo_pair(
        epipolar.left, epipolar.right, epipolar.left_valid, epipolar.right_valid)
    if left.shape != right.shape:
        raise RuntimeError("normalization returned mismatched shapes")
    if not (np.isfinite(left[epipolar.left_valid]).all()
            and np.isfinite(right[epipolar.right_valid]).all()):
        raise RuntimeError("normalization produced non-finite valid pixels")
    return left, right, {"source_low": info.source_low, "source_high": info.source_high,
                         "target_low": info.target_low, "target_high": info.target_high,
                         "scale": info.scale, "offset": info.offset,
                         "low_percentile": 2.0, "high_percentile": 98.0, "clip": False}


# --------------------------------------------------------------------------- #
# Dense matching
# --------------------------------------------------------------------------- #

def match(*, backend: str, left: np.ndarray, right: np.ndarray,
          left_valid: np.ndarray, right_valid: np.ndarray, parameters: dict,
          workspace: Path, threads: int, pin: bool, executable: Path | None = None,
          left_input: Path | None = None, right_input: Path | None = None,
          dl_source: Path | None = None,
          timeout: float = DEFAULT_MATCH_TIMEOUT_SECONDS,
          match_padding_pixels: int = 0) -> Match:
    """Run one registered matcher and return original-grid canonical disparity."""
    return run_backend(backend, MatchRequest(
        left=left, right=right, left_valid=left_valid, right_valid=right_valid,
        parameters=parameters, workspace=workspace, threads=threads, pin=pin,
        executable=executable, left_input=left_input, right_input=right_input,
        dl_source=dl_source, timeout=timeout,
        match_padding_pixels=match_padding_pixels))


# --------------------------------------------------------------------------- #
# Triangulation
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Points:
    lon: np.ndarray
    lat: np.ndarray
    height: np.ndarray
    report: dict


def _percentiles(values: np.ndarray) -> dict:
    if not values.size:
        return {}
    return dict(zip(("min", "p50", "p95", "p99", "max"),
                    map(float, np.percentile(values, [0, 50, 95, 99, 100]))))


def initial_guess(left_rpc, right_rpc, left_xy: np.ndarray, right_xy: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Ground initial guesses from either RPC, falling back to the domain center."""
    h0 = float(np.median([left_rpc.height_off, right_rpc.height_off]))
    initial = np.full((len(left_xy), 3), np.nan, dtype=np.float64)
    unresolved = np.ones(len(left_xy), dtype=bool)
    for rpc, observations in ((left_rpc, left_xy), (right_rpc, right_xy)):
        indices = np.flatnonzero(unresolved & np.all(np.isfinite(observations), axis=1))
        if not indices.size:
            continue
        xy = observations[indices]
        lon, lat, status = cores.localize(rpc, xy[:, 0], xy[:, 1],
                                          np.full(indices.size, h0, dtype=np.float64))
        lon, lat = np.asarray(lon), np.asarray(lat)
        ok = (np.asarray(status) == 0) & np.isfinite(lon) & np.isfinite(lat)
        selected = indices[ok]
        initial[selected, 0], initial[selected, 1], initial[selected, 2] = lon[ok], lat[ok], h0
        unresolved[selected] = False
    if np.any(unresolved):
        def center(rpc, offset: str, bounds: str) -> float:
            value = getattr(rpc, offset, None)
            if value is not None and np.isfinite(value):
                return float(value)
            return float(np.mean(np.asarray(getattr(rpc, bounds), dtype=np.float64)))
        fallback = np.array([
            np.median([center(left_rpc, "long_off", "valid_lon_range"),
                       center(right_rpc, "long_off", "valid_lon_range")]),
            np.median([center(left_rpc, "lat_off", "valid_lat_range"),
                       center(right_rpc, "lat_off", "valid_lat_range")]),
            h0], dtype=np.float64)
        if not np.all(np.isfinite(fallback)):
            raise RuntimeError("RPC domain-center initialization is not finite")
        initial[unresolved] = fallback
    return initial, ~unresolved


def triangulate(*, disparity: np.ndarray, valid: np.ndarray, mapping,
                left_curves: RowCurves, right_curves: RowCurves,
                left_rpc, right_rpc, turbo, chunk_size: int, threads: int) -> Points:
    """Map accepted disparities to ground points with the native RPC solver."""
    timings: dict[str, float] = {}
    started = perf_counter()
    rows, columns = np.nonzero(valid & np.isfinite(disparity))
    candidates = len(rows)
    if not candidates:
        raise RuntimeError("triangulation received zero candidate points")
    left_u = columns.astype(np.float64)
    left_xy = left_curves.evaluate(left_u, rows)
    right_xy = right_curves.evaluate(
        left_u + disparity[rows, columns].astype(np.float64), rows)
    mapped = np.all(np.isfinite(left_xy), axis=1) & np.all(np.isfinite(right_xy), axis=1)
    if not np.all(mapped):
        rows, left_u = rows[mapped], left_u[mapped]
        left_xy, right_xy = left_xy[mapped], right_xy[mapped]
    count = len(left_xy)
    if not count:
        raise RuntimeError("triangulation produced zero mapped points")
    timings["mapping"] = perf_counter() - started

    started = perf_counter()
    initial, localized = initial_guess(left_rpc, right_rpc, left_xy, right_xy)
    timings["initialization"] = perf_counter() - started

    xyz = np.full((count, 3), np.nan, dtype=np.float64)
    status = np.full(count, -1, dtype=np.int16)
    rmse = np.full(count, np.nan, dtype=np.float64)
    condition = np.full(count, np.nan, dtype=np.float64)
    options = turbo.SolverOptions(parallel=threads != 1, thread_count=threads)
    started = perf_counter()
    with cores.native_pool(threads):
        for begin in range(0, count, chunk_size):
            end = min(begin + chunk_size, count)
            result = turbo.triangulate_pair(left_rpc, right_rpc, left_xy[begin:end],
                                            right_xy[begin:end], initial=initial[begin:end],
                                            options=options)
            xyz[begin:end] = result.xyz
            status[begin:end] = result.status
            rmse[begin:end] = result.reprojection_rmse
            condition[begin:end] = result.condition
    timings["solve"] = perf_counter() - started

    accepted = ((status == 0) & np.all(np.isfinite(xyz), axis=1)
                & np.isfinite(rmse) & (rmse <= MAX_REPROJECTION_RMSE_PX))
    if not np.any(accepted):
        raise RuntimeError("triangulation produced zero accepted points")
    points = xyz[accepted]

    sample = slice(None, None, max(1, count // 10_000))
    roundtrip = mapping.original_to_rect("left", left_xy[sample])
    expected = np.column_stack((left_u[sample], rows[sample])).astype(np.float64)
    roundtrip_error = float(np.nanmax(np.linalg.norm(roundtrip - expected, axis=1)))
    if not roundtrip_error <= 0.2:
        raise RuntimeError(f"coordinate round trip failed: {roundtrip_error:.4f} px")

    return Points(points[:, 0], points[:, 1], points[:, 2], {
        "candidate_count": candidates,
        "mapped_count": count,
        "accepted_count": int(accepted.sum()),
        "rejected_count": int(count - accepted.sum()),
        "localized_initial_count": int(localized.sum()),
        "status_counts": {str(int(code)): int(number) for code, number
                          in zip(*np.unique(status, return_counts=True))},
        "reprojection_rmse_px": _percentiles(rmse[np.isfinite(rmse)]),
        "condition": _percentiles(condition[np.isfinite(condition)]),
        "mapping_roundtrip_max_px": roundtrip_error,
        "solve_points_per_second": count / timings["solve"] if timings["solve"] else None,
        "timings_seconds": timings,
    })


# --------------------------------------------------------------------------- #
# Rasterization
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Dsm:
    values: np.ndarray
    crs: CRS
    transform: object
    report: dict


def _transformer(epsg: int) -> Transformer:
    cache = getattr(_TRANSFORMERS, "cache", None)
    if cache is None:
        cache = _TRANSFORMERS.cache = {}
    if epsg not in cache:
        cache[epsg] = Transformer.from_crs(4326, epsg, always_xy=True)
    return cache[epsg]


def rasterize(points: Points, *, resolution: float = 1.0) -> Dsm:
    """Mean height per cell on a north-up 1 m grid in the automatic UTM zone."""
    if float(resolution) != 1.0:
        raise ValueError("this release rasterizes at 1.0 m")
    started = perf_counter()
    finite = np.isfinite(points.lon) & np.isfinite(points.lat) & np.isfinite(points.height)
    lon, lat, height = points.lon[finite], points.lat[finite], points.height[finite]
    if not len(height):
        raise RuntimeError("point cloud contains no finite points")

    centroid = (float(np.mean(lon)), float(np.mean(lat)))
    zone = int(np.floor((centroid[0] + 180.0) / 6.0) + 1)
    if not 1 <= zone <= 60:
        raise RuntimeError(f"automatic UTM zone is invalid: {zone}")
    epsg = (32600 if centroid[1] >= 0 else 32700) + zone
    x, y = _transformer(epsg).transform(lon, lat)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    projected = np.isfinite(x) & np.isfinite(y)
    x, y, height = x[projected], y[projected], height[projected]
    if not len(height):
        raise RuntimeError("UTM projection produced zero finite points")

    xmin, ymax = np.floor(np.min(x)), np.ceil(np.max(y))
    width = max(1, int(np.ceil(np.max(x) - xmin)))
    rows = max(1, int(np.ceil(ymax - np.min(y))))
    cell = (np.clip(np.floor(ymax - y).astype(np.int64), 0, rows - 1) * width
            + np.clip(np.floor(x - xmin).astype(np.int64), 0, width - 1))
    size = rows * width
    count = np.bincount(cell, minlength=size)
    total = np.bincount(cell, weights=height, minlength=size)
    values = np.full(size, np.nan, dtype=np.float32)
    occupied = count > 0
    values[occupied] = (total[occupied] / count[occupied]).astype(np.float32)

    finite_cells = int(np.count_nonzero(occupied))
    if int(count.sum()) != len(height) or not finite_cells:
        raise RuntimeError("rasterization acceptance gate failed")
    transform = from_origin(xmin, ymax, 1.0, 1.0)
    return Dsm(values.reshape(rows, width), CRS.from_epsg(epsg), transform, {
        "centroid_lon_lat": list(centroid),
        "utm_epsg": epsg,
        "grid": {"width": width, "height": rows, "transform": list(transform)},
        "method": "mean",
        "resolution_m": 1.0,
        "input_points": int(len(height)),
        "finite_cells": finite_cells,
        "coverage_percentage": 100.0 * finite_cells / size,
        "north_up": transform.e < 0,
        "nodata": "NaN",
        "timings_seconds": {"rasterize": perf_counter() - started},
    })


def row_curves(mapping, height: int) -> tuple[RowCurves, RowCurves]:
    """Precompute both curve families for one pair; shared by every variant."""
    for side in ("left", "right"):
        if not identity_rect_affine(mapping, side):
            raise RuntimeError(
                f"the {side} rectified frame is not the curve frame; this release "
                "requires the rectifier's identity rectified-coordinate policy")
    return (RowCurves.build(mapping.left, height), RowCurves.build(mapping.right, height))
