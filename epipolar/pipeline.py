from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from osgeo import gdal

from ._deps import rpcfast
from .config import RectificationConfig
from .coordinates import PixelWindow, rpc_is_crop_local
from .dem import read_dem_block, rpc_mean_height_dem
from .geometry import build_mapping
from .mapping import RectificationMapping, load_mapping
from .resample import dense_inverse_maps, write_rectified_pair
from .validation import (
    boundary_validation,
    independent_rpc_validation,
    mapping_validation,
)

gdal.UseExceptions()


@dataclass(frozen=True)
class RectificationResult:
    output_dir: Path
    mapping: RectificationMapping
    model: dict
    report: dict


def _open_info(path: Path) -> tuple[object, int, int]:
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(path)
    return dataset, dataset.RasterXSize, dataset.RasterYSize


def _dem_candidates(meta: dict, pair_dir: Path) -> list[Path]:
    """Resolve optional DEMs without relying on a parent repository layout."""

    configured = meta.get("config", {}).get("inputs", {}).get("dem")
    candidates: list[Path] = []
    if configured:
        value = Path(configured)
        candidates.append(value if value.is_absolute() else pair_dir / value)
        candidates.append(pair_dir.parent / value.name)
    data_roots = [pair_dir / "data", pair_dir.parent / "data"]
    environment_data = os.environ.get("RPC_EPIPOLAR_DATA")
    if environment_data:
        data_roots.insert(0, Path(environment_data))
    source_bundle = Path(__file__).resolve().parents[2] / "data"
    if source_bundle.is_dir():
        data_roots.append(source_bundle)
    standard_names = (
        "MD_20210728_noon_SERC_DSM_EPSG4326_WGS84_ellipsoid_EGM96.tif",
        "COP30_wgs84.tif",
    )
    for root in data_roots:
        if configured:
            candidates.append(root / Path(configured).name)
        candidates.extend(root / name for name in standard_names)
    unique: list[Path] = []
    for value in candidates:
        resolved = value.resolve()
        if resolved.exists() and resolved not in unique:
            unique.append(resolved)
    return unique


def rectify_pair(
    pair_dir: str | Path,
    output_dir: str | Path,
    *,
    dem_path: str | Path | None = None,
    config: RectificationConfig | None = None,
) -> RectificationResult:
    config = config or RectificationConfig()
    pair_dir, output_dir = Path(pair_dir).resolve(), Path(output_dir).resolve()
    paths = {name: pair_dir / filename for name, filename in {
        "left_image": "left.tif", "right_image": "right.tif",
        "left_rpc": "left_rpc.txt", "right_rpc": "right_rpc.txt",
    }.items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing pair inputs: {missing}")
    meta_path = pair_dir / "meta.json"
    has_meta = meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if has_meta else {}
    timings: dict[str, float] = {}
    warnings: list[str] = []
    started = time.perf_counter()
    left_ds, left_width, left_height = _open_info(paths["left_image"])
    right_ds, right_width, right_height = _open_info(paths["right_image"])
    left_window = PixelWindow.from_dict(meta.get("left_crop_window", {}), left_width, left_height)
    right_window = PixelWindow.from_dict(meta.get("right_crop_window", {}), right_width, right_height)
    if (left_window.width, left_window.height) != (left_width, left_height) or (right_window.width, right_window.height) != (right_width, right_height):
        raise ValueError("meta crop dimensions do not match TIFF dimensions")
    # Without metadata there is no recoverable full-image crop origin. The only
    # self-contained image+RPC contract is therefore a chip-local RPC.
    local_rpc = rpc_is_crop_local(meta) if has_meta else True
    if not has_meta:
        warnings.append("meta.json absent: treated RPC files as crop-local image coordinates")
    left_rpc = rpcfast.read_rpc(paths["left_rpc"])
    right_rpc = rpcfast.read_rpc(paths["right_rpc"])
    timings["load"] = time.perf_counter() - started
    left_ds = right_ds = None

    stage = time.perf_counter()
    candidates = [Path(dem_path).resolve()] if dem_path is not None else _dem_candidates(meta, pair_dir)
    if not candidates and not config.allow_rpc_mean_height_fallback:
        raise FileNotFoundError("no DEM candidate is available")
    dem = None
    dem_selection = "explicit" if dem_path is not None else "auto"
    rpc_height_fallback = None
    errors = []
    for candidate in candidates:
        try:
            dem = read_dem_block(candidate, left_rpc, left_window, rpc_is_local=local_rpc,
                                 margin_px=config.dem_margin_px, height_datum="ellipsoid")
            if candidate != candidates[0]:
                warnings.append(f"configured DEM unavailable for footprint; used {candidate}")
            break
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
            if dem_path is not None:
                raise
    if dem is None:
        if dem_path is not None or not config.allow_rpc_mean_height_fallback:
            raise RuntimeError("no DEM covers pair footprint: " + "; ".join(errors))
        mean_height = float((left_rpc.height_off + right_rpc.height_off) / 2.0)
        dem = rpc_mean_height_dem(
            left_rpc,
            left_window,
            rpc_is_local=local_rpc,
            height_m=mean_height,
        )
        dem_selection = "rpc_mean_height_fallback"
        rpc_height_fallback = {
            "left_height_off_m": float(left_rpc.height_off),
            "right_height_off_m": float(right_rpc.height_off),
            "mean_height_m": mean_height,
        }
        warnings.append(
            f"no covering DEM: using constant ellipsoidal height from mean RPC HEIGHT_OFF ({mean_height:.3f} m)"
        )
    declared_datum = meta.get("config", {}).get("inputs", {}).get("dem_height_type")
    if declared_datum and declared_datum.lower() != "ellipsoid":
        raise RuntimeError(f"RPC/DEM height datum mismatch: DEM declares {declared_datum}")
    dem_dataset = gdal.Open(str(dem.path), gdal.GA_ReadOnly) if dem.path.exists() else None
    vertical_formula = (dem_dataset.GetMetadata() or {}).get("vertical_formula", "") if dem_dataset else "constant ellipsoid height from mean RPC HEIGHT_OFF"
    dem_dataset = None
    if "ellipsoid" not in vertical_formula.lower() and dem.path.name.lower().startswith("cop30"):
        warnings.append(
            "COP30 DEM has no embedded vertical-datum formula; ellipsoid height is inferred from the local converted file name/value range"
        )
    timings["dem"] = time.perf_counter() - stage

    stage = time.perf_counter()
    mapping, geometry = build_mapping(
        left_rpc, right_rpc, left_window, right_window, dem,
        rpc_is_local=local_rpc, config=config,
    )
    timings["geometry_and_fit"] = time.perf_counter() - stage
    stage = time.perf_counter()
    base_mapping_report = mapping_validation(mapping, step=config.debug_grid_step_px, seed=config.random_seed)
    base_boundary_report = boundary_validation(mapping, step=config.edge_check_step_px)
    base_rpc_report, base_rpc_records = independent_rpc_validation(
        left_rpc, right_rpc, mapping,
        height_min=float(np.min(geometry.heights)), height_max=float(np.max(geometry.heights)),
        step=config.validation_step_px,
    )
    timings["rpc_validation"] = time.perf_counter() - stage
    if base_mapping_report["status"] != "pass" or base_boundary_report["status"] != "pass" or base_rpc_report["status"] == "reject":
        output_dir.mkdir(parents=True, exist_ok=True)
        failure = {"mapping": base_mapping_report, "boundary": base_boundary_report, "rpc_holdout": base_rpc_report}
        (output_dir / "validation_failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        raise RuntimeError(f"geometry validation rejected pair {pair_dir.name}; see validation_failure.json")

    mapping_report, boundary_report = base_mapping_report, base_boundary_report
    rpc_report, rpc_records = base_rpc_report, base_rpc_records

    stage = time.perf_counter()
    left_maps = dense_inverse_maps(mapping, "left")
    right_maps = dense_inverse_maps(mapping, "right")
    timings["dense_map"] = time.perf_counter() - stage
    stage = time.perf_counter()
    raster_report = write_rectified_pair(paths["left_image"], paths["right_image"], output_dir, left_maps, right_maps)
    timings["resample"] = time.perf_counter() - stage
    if raster_report["status"] != "pass":
        raise RuntimeError("output dtype or band count changed")

    mapping_path = mapping.save(output_dir / "curve_parameters.npz")
    stage = time.perf_counter()
    persisted_mapping_report = mapping_validation(
        load_mapping(mapping_path), step=config.debug_grid_step_px, seed=config.random_seed
    )
    timings["persisted_model_roundtrip"] = time.perf_counter() - stage
    if persisted_mapping_report["status"] != "pass":
        raise RuntimeError("persisted coordinate model failed closed-loop validation after reload")
    dem_input = None if dem_selection == "rpc_mean_height_fallback" else str(dem.path)
    model = {
        "version": "0.4.0a1", "model_format": "rpc-epipolar-rectification-v2",
        "pair_id": meta.get("pair_id", pair_dir.name),
        "inputs": {**{key: str(value) for key, value in paths.items()}, "dem": dem_input},
        "config": config.to_dict(),
        "coordinate_convention": {
            "original": "crop-relative (x,y), integer pixel centers, top-left center=(0,0)",
            "rpc": "crop-relative" if local_rpc else "full-source",
            "rectified": "(u,v), u=column along epipolar curve, v=row",
            "numpy": "[row,col] only in raster IO",
            "metadata_source": "meta.json" if has_meta else "image dimensions + crop-local RPC assumption",
        },
        "crop_windows": {"left": left_window.to_dict(), "right": right_window.to_dict()},
        "height_datum": {
            "rpc": "WGS84 ellipsoid (assumed by RPC)", "dem": dem.height_datum,
            "status": "consistent_with_warning" if any(
                "vertical-datum" in item or "no covering DEM" in item for item in warnings
            ) else "consistent",
            "dem_vertical_formula": vertical_formula or None,
            "rpc_mean_height_fallback": rpc_height_fallback,
        },
        "dem": dem.metadata(),
        "dem_selection": {"mode": dem_selection, "rpc_mean_height": rpc_height_fallback},
        "warnings": warnings,
        "center_geometry": {
            "left_xy": geometry.center_left.tolist(), "right_xy": geometry.center_right.tolist(),
            "ground_lon_lat_height": geometry.center_ground.tolist(),
            "left_direction": mapping.left_frame.direction.tolist(), "left_normal": mapping.left_frame.normal.tolist(),
            "right_direction": mapping.right_frame.direction.tolist(), "right_normal": mapping.right_frame.normal.tolist(),
            "angle_difference_deg": geometry.angle_difference_deg,
            "left_track_residual": geometry.left_track_residual, "right_track_residual": geometry.right_track_residual,
        },
        "output_bounds": {
            **geometry.canvas,
            "final_width": int(mapping.output_size[0]),
            "final_height": int(mapping.output_size[1]),
        },
        "curve_model": {
            "type": "left-referenced normalized local quadratic family with linear row interpolation",
            "parameters": str(mapping_path.name), "anchor_count": int(len(mapping.left.anchors_v)),
            "fallback_anchor_count": geometry.fallback_curve_count,
            "fallback_policy": "right rigid frame outside left-supported common rows",
            "fit_residuals": geometry.curve_residuals,
            "rectified_coordinate_layer": {
                "policy": "identity",
                "left_affine": mapping.left_rect_affine.tolist(),
                "right_affine": mapping.right_rect_affine.tolist(),
            },
        },
        "resampling": {"direction": "reverse", "image": config.image_interpolation, "mask": config.mask_interpolation,
                       "dense_maps_persisted": False, "output_tiff": "tiled DEFLATE BIGTIFF=IF_SAFER"},
        "validation_summary": {
            "mapping": mapping_report["status"],
            "boundary": boundary_report["status"],
            "rpc_holdout": rpc_report["status"],
            "persisted_model_roundtrip": persisted_mapping_report["status"],
        },
    }
    timings["total"] = time.perf_counter() - started
    report = {
        "pair_id": model["pair_id"], "status": "pass",
        "output_size": list(mapping.output_size), "mapping": mapping_report,
        "boundary": boundary_report, "rpc_holdout": rpc_report,
        "persisted_model_roundtrip": persisted_mapping_report,
        "raster_integrity": raster_report,
        "timings_seconds": timings, "warnings": warnings,
    }
    (output_dir / "rectification_model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_lines = [f"pair={model['pair_id']}", "mode=release", "status=pass"]
    log_lines.extend(f"{key}_seconds={value:.6f}" for key, value in timings.items())
    log_lines.extend(f"warning={value}" for value in warnings)
    (output_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return RectificationResult(output_dir, mapping, model, report)
