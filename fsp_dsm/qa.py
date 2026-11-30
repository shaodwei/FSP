"""Numerical QA for a completed tiled mosaic."""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio

from .provenance import stage_document, write_json


def _adjacent(records: list[dict]):
    tolerance = 1e-6
    for index, first in enumerate(records):
        ax0, ay0, ax1, ay1 = first["bounds"]
        for second in records[index + 1:]:
            bx0, by0, bx1, by1 = second["bounds"]
            if abs(ax1 - bx0) < tolerance or abs(bx1 - ax0) < tolerance:
                low, high = max(ay0, by0), min(ay1, by1)
                if low < high:
                    yield first, second, "vertical", ax1 if abs(ax1 - bx0) < tolerance else bx1, low, high
            elif abs(ay1 - by0) < tolerance or abs(by1 - ay0) < tolerance:
                low, high = max(ax0, bx0), min(ax1, bx1)
                if low < high:
                    yield first, second, "horizontal", ay1 if abs(ay1 - by0) < tolerance else by1, low, high


def analyze(summary: dict, output: Path, band_m: float = 5.0) -> dict:
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with rasterio.open(summary["dsm"]) as src:
        values, transform, crs = src.read(1), src.transform, src.crs
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("mosaic contains no finite DSM cells")
    band = max(1, int(round(band_m / abs(transform.a))))
    rows = []
    structural = []
    for first, second, orientation, coordinate, low, high in _adjacent(summary["records"]):
        if first["status"] != "pass" or second["status"] != "pass":
            continue
        if orientation == "vertical":
            center = int(round((coordinate - transform.c) / transform.a))
            row0 = int(round((transform.f - high) / -transform.e)); row1 = int(round((transform.f - low) / -transform.e))
            seam = finite[row0:row1, max(0, center-band):min(values.shape[1], center+band)]
            left = finite[row0:row1, max(0, center-4*band):max(0, center-band)]
            right = finite[row0:row1, min(values.shape[1], center+band):min(values.shape[1], center+4*band)]
        else:
            center = int(round((transform.f - coordinate) / -transform.e))
            col0 = int(round((low - transform.c) / transform.a)); col1 = int(round((high - transform.c) / transform.a))
            seam = finite[max(0, center-band):min(values.shape[0], center+band), col0:col1]
            left = finite[max(0, center-4*band):max(0, center-band), col0:col1]
            right = finite[min(values.shape[0], center+band):min(values.shape[0], center+4*band), col0:col1]
        flank = np.concatenate((left.ravel(), right.ravel()))
        seam_hole = float((~seam).mean() * 100) if seam.size else 100.0
        flank_hole = float((~flank).mean() * 100) if flank.size else 100.0
        full_line = bool(seam.size and not np.any(seam) and np.any(flank))
        row = {"first": first["grid_id"], "second": second["grid_id"],
               "orientation": orientation, "coordinate": coordinate,
               "seam_hole_percentage": seam_hole,
               "flank_hole_percentage": flank_hole,
               "hole_excess_percentage_points": seam_hole - flank_hole,
               "structural_full_nan_seam": full_line}
        rows.append(row)
        if full_line:
            structural.append(row)
    if rows:
        with (output / "seam_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = {
        "status": "fail" if structural else summary["status"],
        "mosaic": summary["dsm"], "crs": str(crs), "shape": list(values.shape),
        "finite_cells": int(finite.sum()), "finite_percentage": float(finite.mean() * 100),
        "planned_tiles": summary["tile_count"], "passed_tiles": summary["passed_tiles"],
        "failed_tiles": summary["failed_tiles"], "seam_band_m": band_m,
        "seam_count": len(rows), "structural_full_nan_seam_count": len(structural),
        "seams": rows,
    }
    write_json(output / "qa.json", report)
    manifest = stage_document(
        stage="qa", status=report["status"], started=started,
        inputs={"mosaic": summary["dsm"]}, parameters={"seam_band_m": band_m},
        checks={"nonempty_finite_support": True,
                "structural_full_nan_seam_count": len(structural)},
        outputs={"qa": str(output / "qa.json"),
                 "seam_metrics": str(output / "seam_metrics.csv") if rows else None},
    )
    write_json(output / "stage.json", manifest)
    return report

