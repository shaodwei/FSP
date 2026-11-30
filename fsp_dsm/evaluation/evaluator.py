from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import rasterio

from .config import EvaluationConfig
from .metrics import error_statistics, gross_error_filter, height_bin_rows
from .raster import (
    align_to_grid,
    difference_fingerprint,
    interior_mask,
    read_native,
    write_float_raster,
    write_mask_raster,
)


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvaluationResult:
    output_dir: Path
    metrics_json: Path
    metrics_csv: Path
    height_metrics_csv: Path
    difference_raster: Path
    difference_cache_dir: Path
    difference_cache_reused: bool
    evaluation_mask: Path | None
    figures: tuple[Path, ...]
    summary: dict[str, Any]
    height_rows: tuple[dict[str, Any], ...]


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return cleaned or "unnamed"


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)
    return path


def _write_single_row_csv(path: Path, row: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _prepare_difference_cache(
    *,
    generated_dsm: Path,
    reference_dsm: Path,
    chm: Path,
    output_root: Path,
    cache_namespace: str,
    scene_id: str,
    case_id: str,
    config: EvaluationConfig,
    force: bool,
) -> tuple[Path, np.ndarray, Path, bool, dict[str, Any], dict[str, Any]]:
    digest, fingerprint_payload = difference_fingerprint(
        generated_dsm, reference_dsm, chm, resampling=config.dsm_resampling
    )
    cache_dir = (
        output_root / config.difference_cache_dirname / _slug(cache_namespace) / _slug(scene_id)
        / f"{_slug(case_id)}__{digest}"
    )
    difference_path = cache_dir / "difference_raw.tif"
    manifest_path = cache_dir / "cache_manifest.json"
    if not force and difference_path.exists() and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("fingerprint") == digest:
                _, grid_metadata = read_native(chm)
                reference = align_to_grid(reference_dsm, grid_metadata, resampling=config.dsm_resampling)
                return difference_path, np.isfinite(reference), cache_dir, True, manifest, grid_metadata
        except (OSError, ValueError, json.JSONDecodeError, rasterio.errors.RasterioError):
            pass

    chm_values, grid_metadata = read_native(chm)
    del chm_values
    if grid_metadata["crs"] is None or not grid_metadata["crs"].is_projected:
        raise ValueError("CHM evaluation grid must use a projected CRS with metre-scale resolution")
    reference = align_to_grid(reference_dsm, grid_metadata, resampling=config.dsm_resampling)
    generated = align_to_grid(generated_dsm, grid_metadata, resampling=config.dsm_resampling)
    reference_valid = np.isfinite(reference)
    overlap = reference_valid & np.isfinite(generated)
    if not np.any(overlap):
        raise ValueError("generated DSM and reference DSM have no valid overlap on the CHM grid")
    difference = np.full(reference.shape, np.nan, dtype=np.float64)
    difference[overlap] = generated[overlap] - reference[overlap]
    write_float_raster(difference_path, difference, grid_metadata["profile"])
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": digest,
        "fingerprint_inputs": fingerprint_payload,
        "difference_convention": "generated DSM - reference DSM",
        "evaluation_grid": "native CHM grid",
        "shape": list(grid_metadata["shape"]),
        "crs": str(grid_metadata["crs"]),
        "transform": list(grid_metadata["transform"]),
        "valid_overlap_count": int(np.count_nonzero(overlap)),
        "artifacts": {
            "difference_raw": str(difference_path.resolve()),
        },
    }
    _write_json(manifest_path, manifest)
    return difference_path, reference_valid, cache_dir, False, manifest, grid_metadata


def _evaluation_digest(difference_digest: str, config: EvaluationConfig) -> str:
    payload = {"difference_fingerprint": difference_digest, "config": config.to_dict()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def evaluate_scene(
    *,
    generated_dsm: str | Path,
    reference_dsm: str | Path,
    chm: str | Path,
    output_root: str | Path,
    site: str | None = None,
    group_id: str | None = None,
    scene_id: str | None = None,
    case_id: str | None = None,
    case_metadata: Mapping[str, Any] | None = None,
    config: EvaluationConfig | None = None,
    force_recompute_difference: bool = False,
) -> EvaluationResult:
    """Evaluate one generated DSM over vegetation on the native CHM grid."""

    generated_dsm = Path(generated_dsm)
    reference_dsm = Path(reference_dsm)
    chm = Path(chm)
    output_root = Path(output_root)
    for path, label in ((generated_dsm, "generated DSM"), (reference_dsm, "reference DSM"), (chm, "CHM")):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    config = config or EvaluationConfig()
    inferred_site = reference_dsm.stem.split("_")[0]
    site = site or inferred_site
    group_id = group_id or site
    scene_id = scene_id or generated_dsm.parent.parent.parent.name
    case_id = case_id or generated_dsm.parent.name
    case_metadata = dict(case_metadata or {})

    (
        difference_path,
        reference_valid,
        cache_dir,
        cache_reused,
        cache_manifest,
        grid_metadata,
    ) = _prepare_difference_cache(
        generated_dsm=generated_dsm,
        reference_dsm=reference_dsm,
        chm=chm,
        output_root=output_root,
        cache_namespace=group_id,
        scene_id=scene_id,
        case_id=case_id,
        config=config,
        force=force_recompute_difference,
    )

    difference, difference_metadata = read_native(difference_path)
    chm_values, chm_metadata = read_native(chm)
    if difference.shape != chm_values.shape or difference_metadata["transform"] != chm_metadata["transform"]:
        raise RuntimeError("cached difference grid no longer matches CHM grid")
    chm_valid = np.isfinite(chm_values)
    ground = chm_valid & (chm_values < config.vegetation_threshold_m)
    vegetation = chm_valid & (chm_values >= config.vegetation_threshold_m)
    interior, edge_details = interior_mask(
        chm_values.shape, chm_metadata["res"], config.edge.distance_m
    )
    eligible_reference = reference_valid & vegetation & interior
    overlap = eligible_reference & np.isfinite(difference)
    if not np.any(eligible_reference):
        raise ValueError("no valid reference vegetation remains after CHM and edge masks")
    retained, gross_details = gross_error_filter(
        difference, overlap, multiplier=config.gross_error.multiplier
    )
    retained_errors = difference[retained]
    statistics = error_statistics(retained_errors, config.accuracy_thresholds_m)
    reference_count = int(np.count_nonzero(eligible_reference))
    overlap_count = int(np.count_nonzero(overlap))
    completeness_mask = overlap & (np.abs(difference) < config.completeness_threshold_m)
    completeness_count = int(np.count_nonzero(completeness_mask))
    coverage = float(overlap_count / reference_count)
    completeness = float(completeness_count / reference_count)
    height_rows = height_bin_rows(
        chm=chm_values,
        edges=config.height_bin_edges_m,
        eligible_reference=eligible_reference,
        overlap=overlap,
        retained=retained,
        difference=difference,
        completeness_threshold_m=config.completeness_threshold_m,
        accuracy_thresholds_m=config.accuracy_thresholds_m,
    )

    evaluation_digest = _evaluation_digest(cache_manifest["fingerprint"], config)
    evaluation_dir = (
        output_root / config.evaluation_dirname / _slug(group_id) / _slug(scene_id)
        / f"{_slug(case_id)}__{evaluation_digest}"
    )
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "site": site,
        "group_id": group_id,
        "scene_id": scene_id,
        "case_id": case_id,
        "difference_convention": "generated DSM - reference DSM",
        "vegetation_threshold_m": config.vegetation_threshold_m,
        "ground_chm_lt_threshold_count": int(np.count_nonzero(ground)),
        "vegetation_chm_ge_threshold_count": int(np.count_nonzero(vegetation)),
        "edge_exclusion_distance_m": config.edge.distance_m,
        "reference_vegetation_count": reference_count,
        "overlap_count_pre_filter": overlap_count,
        "coverage": coverage,
        "retained_count_post_filter": int(np.count_nonzero(retained)),
        "gross_error_rejected_count": gross_details["rejected_count"],
        "gross_error_rejection_rate": gross_details["rejection_rate"],
        "completeness_threshold_m": config.completeness_threshold_m,
        "completeness_count": completeness_count,
        "completeness": completeness,
        "w3r": completeness if config.completeness_threshold_m == 3.0 else None,
        "w3r_percent": (100.0 * completeness) if config.completeness_threshold_m == 3.0 else None,
        **statistics,
    }
    conflicts = sorted(set(case_metadata) & set(summary))
    if conflicts:
        raise ValueError(f"case_metadata conflicts with reserved summary fields: {', '.join(conflicts)}")
    summary = {"group_id": group_id, **case_metadata, **summary}
    metrics_csv_path = _write_single_row_csv(evaluation_dir / "metrics.csv", summary)
    height_identity = {
        "group_id": group_id,
        **case_metadata,
        "site": site,
        "scene_id": scene_id,
        "case_id": case_id,
    }
    height_output_rows = [{**height_identity, **row} for row in height_rows]
    height_csv_path = _write_rows_csv(evaluation_dir / "height_metrics.csv", height_output_rows)

    evaluation_mask_path: Path | None = None
    if config.save_evaluation_masks:
        evaluation_mask_path = write_mask_raster(
            evaluation_dir / "evaluation_masks.tif",
            [
                ("reference_dsm_valid", reference_valid),
                ("chm_valid", chm_valid),
                ("ground_chm_lt_threshold", ground),
                ("vegetation_chm_ge_threshold", vegetation),
                ("interior_after_edge_exclusion", interior),
                ("eligible_reference_vegetation", eligible_reference),
                ("valid_overlap_pre_filter", overlap),
                ("retained_post_filter", retained),
                ("complete_abs_error_lt_threshold", completeness_mask),
            ],
            grid_metadata["profile"],
        )

    figure_paths: list[Path] = []
    if config.make_plots:
        from .visualization import plot_height_metrics, plot_overview

        figure_paths.append(plot_overview(
            chm=chm_values,
            difference=difference,
            vegetation=vegetation,
            interior=interior,
            eligible_reference=eligible_reference,
            overlap=overlap,
            retained=retained,
            completeness_mask=completeness_mask,
            vegetation_threshold_m=config.vegetation_threshold_m,
            completeness_threshold_m=config.completeness_threshold_m,
            gross_filter=gross_details,
            output_path=evaluation_dir / "qc_overview.png",
            dpi=config.plot_dpi,
        ))
        figure_paths.append(plot_height_metrics(
            height_rows, evaluation_dir / "qc_height_metrics.png", config.plot_dpi
        ))

    metrics_document = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "identity": {"group_id": group_id, "site": site, "scene_id": scene_id, "case_id": case_id},
        "case_metadata": case_metadata,
        "inputs": {
            "generated_dsm": str(generated_dsm.resolve()),
            "reference_dsm": str(reference_dsm.resolve()),
            "chm": str(chm.resolve()),
        },
        "config": config.to_dict(),
        "grid": {
            "source": "native CHM grid",
            "shape": list(chm_metadata["shape"]),
            "crs": str(chm_metadata["crs"]),
            "transform": list(chm_metadata["transform"]),
            "edge_exclusion": edge_details,
        },
        "difference_cache": {
            "reused": cache_reused,
            "directory": str(cache_dir.resolve()),
            "fingerprint": cache_manifest["fingerprint"],
            "difference_raw": str(difference_path.resolve()),
        },
        "gross_error_filter": gross_details,
        "completeness_definition": (
            "reference vegetation pixels inside the trusted border with valid generated DSM "
            f"and absolute raw error < {config.completeness_threshold_m:g} m, divided by all "
            "valid reference vegetation pixels inside the trusted border; gross-error filtering is not applied"
        ),
        "summary": summary,
        "height_bins": height_rows,
        "artifacts": {
            "metrics_csv": str(metrics_csv_path.resolve()),
            "height_metrics_csv": str(height_csv_path.resolve()),
            "evaluation_masks": str(evaluation_mask_path.resolve()) if evaluation_mask_path else None,
            "figures": [str(path.resolve()) for path in figure_paths],
        },
        "extension_contract": {
            "sensitivity_row_source": "summary",
            "height_sensitivity_row_source": "height_bins",
            "stable_identity_fields": ["site", "scene_id", "case_id"],
            "parameter_fields_may_be_joined_by": "case_id or an external experiment manifest",
        },
    }
    metrics_json_path = _write_json(evaluation_dir / "metrics.json", metrics_document)
    return EvaluationResult(
        output_dir=evaluation_dir,
        metrics_json=metrics_json_path,
        metrics_csv=metrics_csv_path,
        height_metrics_csv=height_csv_path,
        difference_raster=difference_path,
        difference_cache_dir=cache_dir,
        difference_cache_reused=cache_reused,
        evaluation_mask=evaluation_mask_path,
        figures=tuple(figure_paths),
        summary=summary,
        height_rows=tuple(height_output_rows),
    )
