"""Extract geography-defined cores and mosaic them without resampling."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS

from .config import Config, PairJob
from .engine import PathMapper, engine_region_id
from .inputs import Tile
from .provenance import stage_document, write_json


def _integer(value: float, label: str, tolerance: float = 1e-6) -> int:
    rounded = int(round(value))
    if abs(value - rounded) > tolerance:
        raise ValueError(f"{label} is not grid aligned: {value}")
    return rounded


def extract_core(source: Path, output: Path, bounds: tuple[float, float, float, float],
                 expected_crs: CRS, resolution: float) -> dict:
    xmin, ymin, xmax, ymax = bounds
    width = _integer((xmax - xmin) / resolution, "core width")
    height = _integer((ymax - ymin) / resolution, "core height")
    target = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.open(source) as src:
        if src.crs is None or CRS.from_user_input(src.crs) != expected_crs:
            raise ValueError(f"unexpected DSM CRS: {src.crs} != {expected_crs}")
        if abs(src.transform.a - resolution) > 1e-9 or abs(src.transform.e + resolution) > 1e-9 \
                or abs(src.transform.b) > 1e-12 or abs(src.transform.d) > 1e-12:
            raise ValueError(f"DSM is not north-up at {resolution:g} m: {src.transform}")
        _integer((src.transform.c - xmin) / resolution, "source/core x lattice")
        _integer((src.transform.f - ymax) / resolution, "source/core y lattice")
        left, right = max(xmin, src.bounds.left), min(xmax, src.bounds.right)
        bottom, top = max(ymin, src.bounds.bottom), min(ymax, src.bounds.top)
        if left < right and bottom < top:
            src_col = _integer((left - src.transform.c) / resolution, "source column")
            src_row = _integer((src.transform.f - top) / resolution, "source row")
            copy_width = _integer((right - left) / resolution, "copy width")
            copy_height = _integer((top - bottom) / resolution, "copy height")
            dst_col = _integer((left - xmin) / resolution, "target column")
            dst_row = _integer((ymax - top) / resolution, "target row")
            data = src.read(1, window=((src_row, src_row + copy_height),
                                       (src_col, src_col + copy_width))).astype(np.float32)
            target[dst_row:dst_row + copy_height, dst_col:dst_col + copy_width] = data
    output.parent.mkdir(parents=True, exist_ok=True)
    transform = Affine(resolution, 0.0, xmin, 0.0, -resolution, ymax)
    with rasterio.open(output, "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="float32", crs=expected_crs, transform=transform, nodata=np.nan,
                       tiled=width >= 16 and height >= 16, compress="deflate") as dst:
        dst.write(target, 1)
    return {"core": str(output), "bounds": list(bounds), "width": width, "height": height,
            "finite_cells": int(np.isfinite(target).sum()),
            "finite_percentage": float(np.isfinite(target).mean() * 100)}


def _result_map(run: dict, pair_id: str, match_id: str) -> dict[str, dict]:
    return {str(item["region_id"]): item for item in run.get("results", [])
            if item.get("pair_id") == pair_id and item.get("match_id") == match_id}


def _write_index(path: Path, records: list[dict]) -> None:
    columns = ["grid_id", "grid_status", "status", "error", "source", "core",
               "xmin", "ymin", "xmax", "ymax", "finite_cells", "finite_percentage"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for item in records:
            bounds = item["bounds"]
            writer.writerow({**item, "xmin": bounds[0], "ymin": bounds[1],
                             "xmax": bounds[2], "ymax": bounds[3]})


def build_variant(config: Config, pair: PairJob, tiles: list[Tile], grid_crs: CRS,
                  engine_run: dict, match_id: str, output: Path) -> dict:
    started = perf_counter()
    mapper = PathMapper(config.engine.path_mappings)
    results = _result_map(engine_run, pair.id, match_id)
    records = []
    for tile in tiles:
        result = results.get(engine_region_id(tile.id))
        base = {"grid_id": tile.id, "grid_status": tile.status, "bounds": list(tile.bounds)}
        if result is None or result.get("status") != "pass":
            records.append({**base, "status": "failed", "error": (result or {}).get("error", "not attempted"),
                            "source": None, "core": None, "finite_cells": 0,
                            "finite_percentage": 0.0})
            continue
        source = mapper.to_host(result["dsm"])
        # A matcher failure is an ordinary partial product; a produced raster that
        # violates CRS/resolution/lattice is a pipeline contract failure and must
        # stop the mosaic instead of being disguised as another missing tile.
        record = extract_core(source, output / "tiles" / tile.id / "dsm_core.tif",
                              tile.bounds, grid_crs, config.resolution_m)
        records.append({**base, **record, "status": "pass", "error": None,
                        "source": str(source)})
    xmin = min(tile.bounds[0] for tile in tiles); ymin = min(tile.bounds[1] for tile in tiles)
    xmax = max(tile.bounds[2] for tile in tiles); ymax = max(tile.bounds[3] for tile in tiles)
    width = _integer((xmax - xmin) / config.resolution_m, "mosaic width")
    height = _integer((ymax - ymin) / config.resolution_m, "mosaic height")
    mosaic_path = output / "mosaic" / "dsm_utm.tif"
    mosaic_path.parent.mkdir(parents=True, exist_ok=True)
    transform = Affine(config.resolution_m, 0, xmin, 0, -config.resolution_m, ymax)
    occupied = np.zeros((height, width), dtype=bool)
    finite_sum = 0
    with rasterio.open(mosaic_path, "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="float32", crs=grid_crs, transform=transform, nodata=np.nan,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate") as dst:
        dst.write(np.full((height, width), np.nan, dtype=np.float32), 1)
        for record in records:
            if record["status"] != "pass":
                continue
            with rasterio.open(record["core"]) as src:
                data = src.read(1)
            col = _integer((record["bounds"][0] - xmin) / config.resolution_m, "mosaic column")
            row = _integer((ymax - record["bounds"][3]) / config.resolution_m, "mosaic row")
            window = occupied[row:row + data.shape[0], col:col + data.shape[1]]
            if np.any(window):
                raise ValueError(f"overlapping core write: {record['grid_id']}")
            dst.write(data, 1, window=((row, row + data.shape[0]), (col, col + data.shape[1])))
            window[:] = True
            finite_sum += int(np.isfinite(data).sum())
    with rasterio.open(mosaic_path) as src:
        mosaic_finite = int(np.isfinite(src.read(1)).sum())
    if finite_sum != mosaic_finite:
        raise RuntimeError(f"finite-cell conservation failed: {finite_sum} != {mosaic_finite}")
    _write_index(output / "mosaic" / "tile_index.csv", records)
    passed = sum(item["status"] == "pass" for item in records)
    status = "pass" if passed == len(records) else "partial"
    summary = {"status": status, "match_id": match_id, "pair_id": pair.id,
               "tile_count": len(records), "passed_tiles": passed,
               "failed_tiles": len(records) - passed, "bounds": [xmin, ymin, xmax, ymax],
               "width": width, "height": height, "crs": grid_crs.to_string(),
               "resolution_m": config.resolution_m, "finite_cells": mosaic_finite,
               "dsm": str(mosaic_path), "records": records}
    write_json(output / "mosaic" / "mosaic.json", summary)
    manifest = stage_document(
        stage="mosaic", status=status, started=started,
        inputs={"engine_run": "../../20_engine/run/run.json",
                "planned_tiles": len(tiles)},
        parameters={"match_id": match_id, "resolution_m": config.resolution_m,
                    "resampling": None, "failure_policy": config.failure_policy},
        checks={"unique_core_writes": True, "finite_cell_conservation": True,
                "crs_match": True, "grid_alignment": True,
                "failed_tiles_preserved_as_nan": len(records) - passed},
        outputs={"dsm": str(mosaic_path), "tile_index": str(output / "mosaic" / "tile_index.csv")},
    )
    write_json(output / "stage.json", manifest)
    return summary
