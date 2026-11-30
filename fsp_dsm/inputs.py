"""Validate or materialize one external geographic crop plan."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from pyproj import CRS

from .config import PairJob
from .provenance import file_fingerprint, stage_document, write_json


@dataclass(frozen=True)
class Tile:
    id: str
    status: str
    bounds: tuple[float, float, float, float]
    left_image: Path
    right_image: Path
    left_rpc: Path
    right_rpc: Path


def _tokens(command: tuple[str, ...], pair: PairJob) -> list[str]:
    values = {"config": str(pair.crop.config) if pair.crop.config else "",
              "crop_dir": str(pair.crop.directory)}
    return [item.format_map(values) for item in command]


def _core_bounds(project: dict, properties: dict) -> tuple[float, float, float, float]:
    grid = project["grid"]
    i, j = int(properties["grid_i"]), int(properties["grid_j"])
    x0 = float(grid["origin_x"]) + i * float(grid["tile_size_x_m"])
    y0 = float(grid["origin_y"]) + j * float(grid["tile_size_y_m"])
    return (x0, y0, x0 + float(grid["tile_size_x_m"]),
            y0 + float(grid["tile_size_y_m"]))


def load_tiles(pair: PairJob) -> tuple[list[Tile], CRS, dict]:
    crop = pair.crop.directory
    project_path, grid_path = crop / "project.json", crop / "grid.geojson"
    if not project_path.is_file() or not grid_path.is_file():
        raise FileNotFoundError(f"crop contract is incomplete: {crop}")
    project = json.loads(project_path.read_text(encoding="utf-8"))
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    crs = CRS.from_user_input(project["grid_crs"])
    tiles = []
    for feature in grid["features"]:
        properties = feature["properties"]
        if not properties.get("pair_ready", True):
            continue
        tile_id = str(properties["grid_id"])
        directory = crop / "tiles" / tile_id
        paths = [directory / name for name in (
            pair.crop.left_image_name, pair.crop.right_image_name,
            pair.crop.left_rpc_name, pair.crop.right_rpc_name)]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"tile {tile_id} misses crop assets: {missing}")
        tiles.append(Tile(tile_id, str(properties.get("status", "unknown")),
                          _core_bounds(project, properties), *paths))
    if not tiles:
        raise ValueError(f"crop contains no pair-ready tiles: {crop}")
    ids = [tile.id for tile in tiles]
    if len(ids) != len(set(ids)):
        raise ValueError("crop contains duplicate grid_id values")
    return tiles, crs, {"project": project, "grid_feature_count": len(grid["features"])}


def prepare(pair: PairJob, output: Path) -> tuple[list[Tile], CRS, dict]:
    started = perf_counter()
    contract_exists = (pair.crop.directory / "project.json").is_file() and \
        (pair.crop.directory / "grid.geojson").is_file()
    reused = bool(pair.crop.mode == "external" and contract_exists)
    if pair.crop.mode == "external" and not contract_exists:
        subprocess.run(_tokens(pair.crop.command, pair), check=True, shell=False)
    tiles, crs, metadata = load_tiles(pair)
    manifest = stage_document(
        stage="prepare", status="pass", started=started,
        inputs={"crop_directory": str(pair.crop.directory),
                "project": file_fingerprint(pair.crop.directory / "project.json"),
                "grid": file_fingerprint(pair.crop.directory / "grid.geojson")},
        parameters={"mode": pair.crop.mode, "pair_id": pair.id},
        checks={"tile_count": len(tiles), "unique_tile_ids": True, "reused": reused,
                "all_assets_present": True, "grid_crs": crs.to_string()},
        outputs={"tile_ids": [tile.id for tile in tiles]},
    )
    write_json(output / "stage.json", manifest)
    return tiles, crs, metadata
