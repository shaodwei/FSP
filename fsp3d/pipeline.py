"""Orchestration: one process, one dataflow, one report.

Per pair the shared prologue runs once — rectification (reused from the epipolar
cache when the inputs are unchanged), joint normalization, optional MGM input files,
the RPC models and the row-cached curve coefficients. Every matcher variant then
consumes that prologue independently, so the variants are a flat parallel job
queue and nothing between matching and the DSM ever reaches the disk.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import threading
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from . import cores, sampling, stages
from .config import Config, Pair, Variant, canonical

INDEX_COLUMNS = ("region_id", "pair_id", "match_id", "name", "status", "backend",
                 "method", "device", "measure", "window", "P1", "P2", "points",
                 "finite_cells", "coverage_percentage", "utm_epsg", "seconds", "dsm")
TIMING_COLUMNS = ("region_id", "pair_id", "match_id", "name", "status", "backend",
                  "method", "device", "measure", "window", "P1", "P2",
                  "match_seconds", "triangulate_seconds",
                  "rasterize_seconds", "total_seconds")


def write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            sleep(0.05 * (attempt + 1))
    return path


def materialize_sampled_pairs(config: Config, output: Path) -> tuple[list[Pair], list[dict]]:
    """Create each unique sampled view once, then substitute explicit paths in pairs."""
    settings = config.input_sampling
    if not settings.enabled:
        return list(config.pairs), []
    cache: dict[tuple[Path, Path], sampling.SamplingResult] = {}
    reports: list[dict] = []

    def sampled(image: Path, rpc: Path) -> sampling.SamplingResult:
        key = (image.resolve(), rpc.resolve())
        if key not in cache:
            result = sampling.downsample_image_rpc(
                image=key[0], rpc=key[1], output_root=output / "sampled_inputs",
                source_resolution_m=settings.source_resolution_m,
                target_resolution_m=settings.target_resolution_m,
            )
            cache[key] = result
            reports.append({
                "source_image": str(key[0]), "source_rpc": str(key[1]),
                "sampled_image": str(result.image), "sampled_rpc": str(result.rpc),
                "manifest": str(result.manifest), "reused": result.reused,
                "status": result.report["status"],
            })
        return cache[key]

    pairs = []
    for pair in config.pairs:
        left = sampled(pair.left_image, pair.left_rpc)
        right = sampled(pair.right_image, pair.right_rpc)
        pairs.append(replace(
            pair,
            left_image=left.image, right_image=right.image,
            left_rpc=left.rpc, right_rpc=right.rpc,
            source_left_image=pair.left_image, source_right_image=pair.right_image,
            source_left_rpc=pair.left_rpc, source_right_rpc=pair.right_rpc,
            input_sampling={
                "source_resolution_m": settings.source_resolution_m,
                "target_resolution_m": settings.target_resolution_m,
                "left_manifest": str(left.manifest),
                "right_manifest": str(right.manifest),
            },
        ))
    write_json(output / "sampled_inputs" / "index.json", {
        "status": "pass", "count": len(reports), "items": reports,
    })
    return pairs, reports


def _timing_row(report: dict) -> dict:
    parameters = report.get("effective_parameters", {})
    timings = report.get("timings_seconds", {})
    return {
        "region_id": report["region_id"], "pair_id": report["pair_id"],
        "match_id": report.get("match_id"), "name": report.get("name"),
        "status": report["status"], "backend": report.get("backend"),
        "method": parameters.get("model", parameters.get("measure")),
        "device": parameters.get("device"), "measure": parameters.get("measure"),
        "window": parameters.get("window"), "P1": parameters.get("P1"),
        "P2": parameters.get("P2"),
        "match_seconds": timings.get("match"),
        "triangulate_seconds": timings.get("triangulate"),
        "rasterize_seconds": timings.get("rasterize"),
        "total_seconds": timings.get("total"),
    }


def write_timing_summary(output: Path, status: str, wall_seconds: float,
                         results: list[dict]) -> dict:
    """Write total wall time plus one row per pair and effective parameter set."""
    rows = [_timing_row(item) for item in results if "match_id" in item]
    durations = [float(row["total_seconds"]) for row in rows
                 if row["status"] == "pass" and row["total_seconds"] is not None]
    report = {
        "status": status,
        "total_wall_seconds": wall_seconds,
        "parameter_task_count": len(rows),
        "passed_parameter_task_count": len(durations),
        "sum_parameter_task_seconds": sum(durations),
        "average_parameter_task_seconds": sum(durations) / len(durations) if durations else None,
        "items": rows,
    }
    write_json(output / "timing_summary.json", report)
    with (output / "timing_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TIMING_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return report


def write_progress(output: Path, *, status: str, expected: int,
                   variants_per_pair: int, results: list[dict], started: float) -> dict:
    attempted = [item for item in results if "match_id" in item]
    failed_pairs = sum("match_id" not in item and item.get("status") == "failed"
                       for item in results)
    not_attempted = failed_pairs * variants_per_pair
    completed = min(expected, len(attempted) + not_attempted)
    passed = sum(item.get("status") == "pass" for item in attempted)
    failed = len(attempted) - passed
    elapsed = perf_counter() - started
    durations = [float(item.get("timings_seconds", {}).get("total"))
                 for item in attempted
                 if item.get("timings_seconds", {}).get("total") is not None]
    average = sum(durations) / len(durations) if durations else None
    rate = completed / elapsed if completed and elapsed > 0 else 0.0
    eta = (expected - completed) / rate if rate > 0 and status == "running" else 0.0
    progress = {
        "status": status,
        "process_id": os.getpid(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "total": expected, "completed": completed, "pass": passed,
            "failed": failed, "not_attempted": not_attempted,
            "pending": max(0, expected - completed),
        },
        "elapsed_seconds": elapsed,
        "average_task_seconds": average,
        "throughput_tasks_per_second": rate,
        "estimated_remaining_seconds": eta,
    }
    write_json(output / "progress.json", progress)
    return progress


@dataclass
class PairContext:
    """Everything a matcher variant needs from its pair, and nothing else."""
    pair: Pair
    directory: Path
    workspace: Path
    mapping: object
    left_valid: np.ndarray
    right_valid: np.ndarray
    left_curves: object
    right_curves: object
    left_rpc: object
    right_rpc: object
    match_padding_pixels: int = 0
    normalized: dict = field(repr=False, default_factory=dict)
    inputs: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    outstanding: int = 0

    def mgm_input(self, input_format: str) -> tuple[Path, Path]:
        """Materialize MGM's input files once per pair and format."""
        with self.lock:
            key = (input_format, self.match_padding_pixels)
            if key not in self.inputs:
                paths = []
                for side in ("left", "right"):
                    values, valid = self.normalized[side]
                    array = stages.mgm_input_array(values, valid, input_format)
                    if self.match_padding_pixels:
                        array = np.pad(
                            array, self.match_padding_pixels, mode="constant",
                            constant_values=0)
                    path = self.workspace / (
                        f"{side}_{input_format}_pad{self.match_padding_pixels}.tif")
                    stages.write_raster(path, array, compress=None)
                    paths.append(path)
                self.inputs[key] = tuple(paths)
            return self.inputs[key]

    def release(self) -> None:
        self.normalized.clear()
        shutil.rmtree(self.workspace, ignore_errors=True)


def epipolar_directory(config: Config, pair: Pair, output: Path) -> Path:
    root = Path(config.outputs.epipolar_cache).resolve() if config.outputs.epipolar_cache \
        else output / "epipolar"
    identity = canonical({
        "inputs": [cores.fingerprint(path) for path in
                   (pair.left_image, pair.right_image, pair.left_rpc, pair.right_rpc)],
        "height_margin_m": stages.HEIGHT_MARGIN_M,
    })
    digest = sha256(identity.encode()).hexdigest()[:12]
    return root / f"{pair.region_id}__{pair.pair_id}__{digest}"


def resolve_match_padding(config: Config) -> tuple[int, dict]:
    """Resolve a common invalid black border for every MGM variant in a run."""
    configured = config.input_sampling.match_padding_pixels
    if configured != "auto":
        pixels = int(configured)
        return pixels, {"mode": "fixed", "pixels_each_side": pixels}
    maximum_disparity = int(np.ceil(max(
        abs(float(variant.parameters[name]))
        for variant in config.variants
        for name in ("disparity_min", "disparity_max")
    )))
    maximum_half_window = max(
        (int(variant.parameters.get("window") or 1) // 2
         for variant in config.variants), default=0)
    guard = 2
    pixels = maximum_disparity + maximum_half_window + guard
    return pixels, {
        "mode": "auto",
        "pixels_each_side": pixels,
        "maximum_absolute_disparity_pixels": maximum_disparity,
        "maximum_half_window_pixels": maximum_half_window,
        "guard_pixels": guard,
        "formula": "ceil(max_abs_disparity) + max_window_half_width + guard",
    }


def prepare_pair(config: Config, pair: Pair, output: Path) -> PairContext:
    """Rectify and normalize once, staging backend-specific reusable inputs."""
    started = perf_counter()
    timings: dict[str, float] = {}
    directory = output / pair.region_id / pair.pair_id
    cache = epipolar_directory(config, pair, output)

    phase = perf_counter()
    epipolar = stages.rectify(
        left_image=pair.left_image, right_image=pair.right_image,
        left_rpc=pair.left_rpc, right_rpc=pair.right_rpc, directory=cache,
        rectifier_source=config.rectifier_source, reuse=config.outputs.reuse_epipolar)
    timings["rectify"] = perf_counter() - phase

    phase = perf_counter()
    left, right, normalization = stages.normalize(epipolar, config.root)
    timings["normalize"] = perf_counter() - phase

    phase = perf_counter()
    height = left.shape[0]
    left_curves, right_curves = stages.row_curves(epipolar.mapping, height)
    timings["curves"] = perf_counter() - phase

    match_padding_pixels, padding_report = resolve_match_padding(config)
    context = PairContext(
        pair=pair, directory=directory,
        workspace=Path(tempfile.mkdtemp(prefix=f"fsp3d_{pair.pair_id}_")),
        mapping=epipolar.mapping,
        left_valid=epipolar.left_valid, right_valid=epipolar.right_valid,
        left_curves=left_curves, right_curves=right_curves,
        left_rpc=cores.read_rpc(pair.left_rpc), right_rpc=cores.read_rpc(pair.right_rpc),
        match_padding_pixels=match_padding_pixels,
        normalized={"left": (left, epipolar.left_valid),
                    "right": (right, epipolar.right_valid)},
    )
    phase = perf_counter()
    if config.match_backend == "mgm":
        for input_format in {
                variant.parameters["input_format"] for variant in config.variants}:
            context.mgm_input(input_format)
    timings["mgm_inputs"] = perf_counter() - phase
    if config.match_backend == "mgm":
        context.normalized.clear()

    context.report = {
        "region_id": pair.region_id, "pair_id": pair.pair_id, "site": pair.site,
        "convergence_angle_deg": pair.convergence_angle_deg,
        "inputs": {name: str(path) for name, path in (
            ("left_image", pair.left_image), ("right_image", pair.right_image),
            ("left_rpc", pair.left_rpc), ("right_rpc", pair.right_rpc))},
        "source_inputs": ({name: str(path) for name, path in (
            ("left_image", pair.source_left_image), ("right_image", pair.source_right_image),
            ("left_rpc", pair.source_left_rpc), ("right_rpc", pair.source_right_rpc))}
            if pair.source_left_image is not None else None),
        "input_sampling": pair.input_sampling,
        "epipolar": {
            "directory": str(cache),
            "reused": epipolar.reused,
            "size": [int(left.shape[1]), int(height)],
            "validation": epipolar.validation,
        },
        "normalization": normalization,
        "match_padding": padding_report,
        "timings_seconds": {**timings, "total": perf_counter() - started},
    }
    write_json(directory / "pair.json", context.report)
    return context


def run_variant(config: Config, context: PairContext, variant: Variant,
                threads: int, pin: bool, turbo) -> dict:
    """Match, triangulate and rasterize one backend parameter set."""
    started = perf_counter()
    directory = context.directory / variant.directory
    report_path = directory / "variant.json"
    if report_path.is_file():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            dsm_path = Path(cached.get("dsm", ""))
            if not dsm_path.is_absolute():
                dsm_path = (directory / dsm_path).resolve()
            if (cached.get("status") == "pass"
                    and cached.get("match_id") == variant.match_id
                    and cached.get("effective_parameters") == variant.parameters
                    and cached.get("region_id") == context.pair.region_id
                    and cached.get("pair_id") == context.pair.pair_id
                    and dsm_path.is_file()):
                return {**cached, "resumed": True}
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    left_input = right_input = None
    if variant.backend == "mgm":
        left_input, right_input = context.mgm_input(variant.parameters["input_format"])
    left = context.normalized.get("left", (np.empty(0),))[0]
    right = context.normalized.get("right", (np.empty(0),))[0]

    workspace = Path(tempfile.mkdtemp(prefix=f"{variant.backend}_", dir=context.workspace))
    try:
        matched = stages.match(
            backend=variant.backend, left=left, right=right,
            left_input=left_input, right_input=right_input,
            left_valid=context.left_valid, right_valid=context.right_valid,
            parameters=variant.parameters, executable=config.mgm_executable,
            dl_source=config.dl_source, workspace=workspace, threads=threads, pin=pin,
            match_padding_pixels=context.match_padding_pixels)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    if config.outputs.disparity:
        stages.write_raster(directory / "disparity.tif", matched.disparity, nodata=np.nan)

    points = stages.triangulate(
        disparity=matched.disparity, valid=matched.valid, mapping=context.mapping,
        left_curves=context.left_curves, right_curves=context.right_curves,
        left_rpc=context.left_rpc, right_rpc=context.right_rpc, turbo=turbo,
        chunk_size=config.runtime.chunk_size, threads=threads)
    if config.outputs.point_cloud:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "points.npz", lon=points.lon, lat=points.lat,
                 height=points.height)

    dsm = stages.rasterize(points, resolution=config.runtime.resolution_m)
    dsm_path = stages.write_raster(directory / "dsm_utm.tif", dsm.values,
                                   nodata=np.nan, crs=dsm.crs, transform=dsm.transform)
    total = perf_counter() - started
    report = {
        "match_id": variant.match_id, "name": variant.name, "status": "pass",
        "backend": variant.backend,
        "region_id": context.pair.region_id, "pair_id": context.pair.pair_id,
        "effective_parameters": variant.parameters,
        "pair_input_fingerprints": {
            name: cores.fingerprint(path) for name, path in (
                ("left_image", context.pair.left_image),
                ("right_image", context.pair.right_image),
                ("left_rpc", context.pair.left_rpc),
                ("right_rpc", context.pair.right_rpc))
        },
        "match": matched.report, "triangulate": points.report, "raster": dsm.report,
        "dsm": str(dsm_path),
        "timings_seconds": {
            "match": matched.report["timings_seconds"]["total"],
            "triangulate": sum(points.report["timings_seconds"].values()),
            "rasterize": dsm.report["timings_seconds"]["rasterize"],
            "total": total,
        },
    }
    write_json(directory / "variant.json", report)
    return report


def _index_row(report: dict) -> dict:
    parameters = report.get("effective_parameters", {})
    raster = report.get("raster", {})
    return {
        "region_id": report["region_id"], "pair_id": report["pair_id"],
        "match_id": report.get("match_id"), "name": report.get("name"),
        "status": report["status"], "backend": report.get("backend"),
        "method": parameters.get("model", parameters.get("measure")),
        "device": parameters.get("device"),
        "measure": parameters.get("measure"), "window": parameters.get("window"),
        "P1": parameters.get("P1"), "P2": parameters.get("P2"),
        "points": report.get("triangulate", {}).get("accepted_count"),
        "finite_cells": raster.get("finite_cells"),
        "coverage_percentage": raster.get("coverage_percentage"),
        "utm_epsg": raster.get("utm_epsg"),
        "seconds": round(report.get("timings_seconds", {}).get("total", 0.0), 3),
        "dsm": report.get("dsm"),
    }


def _failure(kind: str, identity: dict, exc: BaseException) -> dict:
    return {**identity, "status": "failed", "stage": kind,
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def _collect_pair(future: Future, pair: Pair, results: list[dict]) -> PairContext | None:
    """Take a finished prologue, or record its failure and skip the pair."""
    try:
        context = future.result()
    except Exception as exc:
        results.append(_failure("pair", {"region_id": pair.region_id,
                                         "pair_id": pair.pair_id}, exc))
        print(f"[fail] {pair.key}: {exc}")
        return None
    reused = ", epipolar reused" if context.report["epipolar"]["reused"] else ""
    print(f"[pair] {pair.key} ready "
          f"({context.report['timings_seconds']['total']:.2f}s{reused})")
    return context


def _collect_variant(future: Future, context: PairContext, variant: Variant,
                     results: list[dict]) -> None:
    """Take a finished variant and free the pair once its last one lands."""
    try:
        report = future.result()
        resumed = ", resumed" if report.get("resumed") else ""
        print(f"[done] {context.pair.key} {variant.name} "
              f"{report['timings_seconds']['total']:.2f}s "
              f"({report['raster']['finite_cells']} cells{resumed})")
    except Exception as exc:
        report = _failure("variant", {
            "region_id": context.pair.region_id, "pair_id": context.pair.pair_id,
            "match_id": variant.match_id, "name": variant.name,
            "backend": variant.backend,
            "effective_parameters": variant.parameters}, exc)
        print(f"[fail] {context.pair.key} {variant.name}: {exc}")
    results.append(report)
    context.outstanding -= 1
    if context.outstanding == 0:
        context.release()


def run(config: Config, output: Path, *, pair_id: str | None = None) -> dict:
    """Execute the whole configuration and return the run report."""
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    existing_run_path = output / "run.json"
    if existing_run_path.is_file():
        existing = json.loads(existing_run_path.read_text(encoding="utf-8"))
        previous = existing.get("config_fingerprint")
        current = config.fingerprint()
        if previous is not None and previous != current:
            raise RuntimeError(
                f"refusing to resume {output}: config fingerprint changed "
                f"from {previous} to {current}")
    sampled_pairs, sampling_reports = materialize_sampled_pairs(config, output)
    pairs = [pair for pair in sampled_pairs if pair_id in (None, pair.pair_id)]
    if not pairs:
        raise ValueError(f"no planned pair matches --pair-id {pair_id!r}")

    # Resolve native cores before any worker starts. MGM is optional for DL-only
    # plans; triangulation remains common to every matching backend.
    turbo, extension = cores.triangulator(config.rpctri_source)
    mgm_version = cores.mgm_version(config.mgm_executable) \
        if config.match_backend == "mgm" else None

    # One thread budget, split once. Every nested pool -- MGM's OpenMP, OpenCV
    # inside the rectifier, rpctri_turbo's native pool -- gets the same
    # per-worker share, so `workers * share` never exceeds the budget.
    workers, share = config.runtime.split(len(pairs) * len(config.variants))
    opencv_threads = cores.limit_opencv_threads(share)

    summary = {
        "status": "running",
        "config": str(config.path),
        "config_fingerprint": config.fingerprint(),
        "runtime": {
            "thread_budget": config.runtime.budget(), "workers": workers,
            "threads_per_worker": share, "opencv_threads": opencv_threads,
            "process_id": os.getpid(),
        },
        "tools": {
            "matcher_backend": config.match_backend,
            "mgm": mgm_version,
            "mgm_sha256": cores.fingerprint(config.mgm_executable)
            if config.match_backend == "mgm" else None,
            "dl_source": str(config.dl_source) if config.match_backend == "dl" else None,
            "rpctri_turbo_kernel": turbo.active_kernel(),
            "rpctri_turbo_extension": str(extension),
        },
        "outputs": {"disparity": config.outputs.disparity,
                    "point_cloud": config.outputs.point_cloud},
        "input_sampling": {
            "source_resolution_m": config.input_sampling.source_resolution_m,
            "target_resolution_m": config.input_sampling.target_resolution_m,
            "resampling": config.input_sampling.resampling,
            "scale_disparity_range": config.input_sampling.scale_disparity_range,
            "match_padding_pixels": config.input_sampling.match_padding_pixels,
            "resolved_match_padding": resolve_match_padding(config)[1],
            "disparity_range_scale": 1.0 / config.input_sampling.scale_factor,
            "effective_disparity_ranges": sorted({
                (variant.parameters["disparity_min"], variant.parameters["disparity_max"])
                for variant in config.variants}),
            "sampled_view_count": len(sampling_reports),
            "items": sampling_reports,
        },
        "pairs": [pair.key for pair in pairs],
        "rejected_pairs": list(config.rejected_pairs),
        "variants": [{"match_id": variant.match_id, "name": variant.name,
                      "backend": variant.backend,
                      "parameters": variant.parameters} for variant in config.variants],
        "results": [],
    }
    write_json(output / "run.json", summary)

    results: list[dict] = []
    expected = len(pairs) * len(config.variants)
    write_progress(output, status="running", expected=expected,
                   variants_per_pair=len(config.variants), results=results, started=started)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fsp3d") as pool:
        pending: dict[Future, tuple[str, object]] = {
            pool.submit(prepare_pair, config, pair, output): ("pair", pair)
            for pair in pairs
        }
        # A pair's variants are only queued once its prologue lands, so this loop
        # both drains and grows `pending`. Nothing waits on the pool from inside
        # the pool, so it cannot deadlock.
        while pending:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for future in done:
                kind, item = pending.pop(future)
                if kind == "variant":
                    _collect_variant(future, *item, results)
                elif context := _collect_pair(future, item, results):
                    context.outstanding = len(config.variants)
                    for variant in config.variants:
                        job = pool.submit(run_variant, config, context, variant,
                                          share, workers == 1, turbo)
                        pending[job] = ("variant", (context, variant))
                write_progress(output, status="running", expected=expected,
                               variants_per_pair=len(config.variants),
                               results=results, started=started)

    results.sort(key=lambda item: (item["region_id"], item["pair_id"], item.get("name", "")))
    # A failed pair records one entry and never reaches its variants, so the
    # variant counts are taken from the entries that carry a match id.
    attempted = [item for item in results if "match_id" in item]
    passed = [item for item in attempted if item["status"] == "pass"]
    summary["results"] = results
    summary["status"] = "pass" if len(passed) == expected else "partial"
    summary["counts"] = {"expected": expected, "pass": len(passed),
                         "failed": len(attempted) - len(passed),
                         "not_attempted": expected - len(attempted),
                         "failed_pairs": len(results) - len(attempted)}
    wall_seconds = perf_counter() - started
    summary["timings_seconds"] = {"total": wall_seconds}
    write_json(output / "run.json", summary)
    with (output / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(INDEX_COLUMNS))
        writer.writeheader()
        writer.writerows(_index_row(item) for item in results)
    write_timing_summary(output, summary["status"], wall_seconds, results)
    write_progress(output, status=summary["status"], expected=expected,
                   variants_per_pair=len(config.variants), results=results, started=started)
    return summary
