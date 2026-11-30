from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def _path_signature(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def difference_fingerprint(
    generated_dsm: Path,
    reference_dsm: Path,
    chm: Path,
    *,
    resampling: str,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "schema_version": 1,
        "generated_dsm": _path_signature(generated_dsm),
        "reference_dsm": _path_signature(reference_dsm),
        "evaluation_grid": _path_signature(chm),
        "resampling": resampling,
        "difference_convention": "generated_minus_reference",
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    return digest, payload


def read_native(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as dataset:
        values = dataset.read(1, masked=True).filled(np.nan).astype(np.float64)
        metadata = {
            "profile": dataset.profile.copy(),
            "transform": dataset.transform,
            "crs": dataset.crs,
            "shape": dataset.shape,
            "bounds": dataset.bounds,
            "res": dataset.res,
        }
    return values, metadata


def align_to_grid(
    source_path: Path,
    grid_metadata: dict[str, Any],
    *,
    resampling: str,
) -> np.ndarray:
    destination = np.full(grid_metadata["shape"], np.nan, dtype=np.float32)
    method = getattr(Resampling, resampling)
    with rasterio.open(source_path) as source:
        source_values = source.read(1, masked=True).filled(np.nan).astype(np.float32)
        if source.crs is None or grid_metadata["crs"] is None:
            raise ValueError(f"both rasters require a CRS; missing for {source_path}")
        reproject(
            source=source_values,
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=np.nan,
            dst_transform=grid_metadata["transform"],
            dst_crs=grid_metadata["crs"],
            dst_nodata=np.nan,
            resampling=method,
            init_dest_nodata=True,
        )
    return destination.astype(np.float64)


def write_float_raster(path: Path, values: np.ndarray, grid_profile: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = grid_profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=np.nan,
        compress="deflate",
        predictor=3,
    )
    profile.pop("photometric", None)
    temporary = path.with_name(f".{path.name}.tmp")
    with rasterio.open(temporary, "w", **profile) as dataset:
        dataset.write(values.astype(np.float32), 1)
        dataset.set_band_description(1, "generated_dsm_minus_reference_dsm_m")
    os.replace(temporary, path)
    return path


def write_mask_raster(
    path: Path,
    masks: list[tuple[str, np.ndarray]],
    grid_profile: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = grid_profile.copy()
    profile.update(
        driver="GTiff",
        count=len(masks),
        dtype="uint8",
        nodata=None,
        compress="deflate",
        predictor=2,
    )
    profile.pop("photometric", None)
    temporary = path.with_name(f".{path.name}.tmp")
    with rasterio.open(temporary, "w", **profile) as dataset:
        for index, (name, mask) in enumerate(masks, start=1):
            dataset.write(np.asarray(mask, dtype=np.uint8), index)
            dataset.set_band_description(index, name)
    os.replace(temporary, path)
    return path


def interior_mask(shape: tuple[int, int], res: tuple[float, float], distance_m: float) -> tuple[np.ndarray, dict[str, Any]]:
    rows, columns = shape
    x_resolution, y_resolution = map(abs, res)
    crop_columns = int(math.ceil(distance_m / x_resolution)) if distance_m else 0
    crop_rows = int(math.ceil(distance_m / y_resolution)) if distance_m else 0
    if 2 * crop_rows >= rows or 2 * crop_columns >= columns:
        raise ValueError(
            f"edge exclusion ({distance_m:g} m -> {crop_rows} rows, {crop_columns} columns) "
            f"removes the full {rows}x{columns} evaluation grid"
        )
    mask = np.zeros(shape, dtype=bool)
    row_stop = rows - crop_rows if crop_rows else rows
    column_stop = columns - crop_columns if crop_columns else columns
    mask[crop_rows:row_stop, crop_columns:column_stop] = True
    return mask, {
        "distance_m": float(distance_m),
        "excluded_rows_each_side": crop_rows,
        "excluded_columns_each_side": crop_columns,
        "grid_resolution_x_m": x_resolution,
        "grid_resolution_y_m": y_resolution,
    }

