from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

from .config import EvaluationConfig
from .evaluator import evaluate_scene


INDEX_METADATA_FIELDS = (
    "pair_id", "match_id", "name", "measure", "window", "P1", "P2",
    "points", "finite_cells", "coverage_percentage", "utm_epsg", "seconds",
)
INTEGER_FIELDS = {"window", "P1", "P2", "points", "finite_cells", "utm_epsg"}
FLOAT_FIELDS = {"coverage_percentage", "seconds"}
AGGREGATE_METRICS = (
    "rmse_m", "mae_m", "signed_mean_m", "signed_median_m", "std_m", "nmad_m",
    "abs_p90_m", "abs_p95_m", "completeness", "coverage",
    "gross_error_rejection_rate", "within_1m_rate", "within_2m_rate", "within_3m_rate",
)


@dataclass(frozen=True)
class BatchTask:
    group_id: str
    site: str
    scene_id: str
    case_id: str
    generated_dsm: str
    reference_dsm: str
    chm: str
    output_root: str
    metadata: dict[str, Any]
    config: EvaluationConfig


def _infer_site(group_id: str) -> str:
    """Infer the supported site token even when a backend prefix is present."""
    tokens = {token.upper() for token in group_id.split("_")}
    matches = tokens & {"GPNA", "SERC"}
    if len(matches) != 1:
        raise ValueError(
            f"group name must contain exactly one supported site token: {group_id}"
        )
    return matches.pop()


def _convert_metadata(row: dict[str, str] | None, relative_path: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {"source_relative_path": relative_path}
    if row is None:
        return metadata
    for field in INDEX_METADATA_FIELDS:
        value = row.get(field, "")
        if value == "":
            metadata[field] = None
        elif field in INTEGER_FIELDS:
            metadata[field] = int(float(value))
        elif field in FLOAT_FIELDS:
            metadata[field] = float(value)
        else:
            metadata[field] = value
    return metadata


def _index_lookup(group_dir: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    index_path = group_dir / "index.csv"
    if not index_path.exists():
        return {}
    with index_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return {
        (row.get("region_id", ""), row.get("pair_id", ""), row.get("match_id", "")): row
        for row in rows
    }


def _case_identity(group_dir: Path, dsm_path: Path) -> tuple[str, str, str]:
    relative = dsm_path.relative_to(group_dir)
    if len(relative.parts) < 4:
        raise ValueError(f"unexpected DSM path layout: {dsm_path}")
    scene_id, pair_id, case_id = relative.parts[:3]
    match_id = case_id.rsplit("__", 1)[-1]
    return scene_id, pair_id, match_id


def _run_task(task: BatchTask) -> dict[str, Any]:
    result = evaluate_scene(
        generated_dsm=task.generated_dsm,
        reference_dsm=task.reference_dsm,
        chm=task.chm,
        output_root=task.output_root,
        site=task.site,
        group_id=task.group_id,
        scene_id=task.scene_id,
        case_id=task.case_id,
        case_metadata=task.metadata,
        config=task.config,
    )
    return {
        "summary": {
            **result.summary,
            "metrics_csv": str(result.metrics_csv.resolve()),
            "height_metrics_csv": str(result.height_metrics_csv.resolve()),
            "difference_raw": str(result.difference_raster.resolve()),
            "difference_cache_reused": result.difference_cache_reused,
        },
        "height_rows": list(result.height_rows),
        "status": {
            "group_id": task.group_id,
            "site": task.site,
            "scene_id": task.scene_id,
            "pair_id": task.metadata.get("pair_id"),
            "case_id": task.case_id,
            "match_id": task.metadata.get("match_id"),
            "source_relative_path": task.metadata.get("source_relative_path"),
            "status": "success",
            "reason": "",
            "metrics_csv": str(result.metrics_csv.resolve()),
            "difference_raw": str(result.difference_raster.resolve()),
        },
    }


def _write_rows(path: Path, rows: list[dict[str, Any]], fallback_columns: Iterable[str]) -> Path:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    if not columns:
        columns = list(fallback_columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    # On Windows, a short-lived reader (spreadsheet preview, antivirus, or a
    # progress monitor) can momentarily deny the atomic replacement.  Preserve
    # the atomic-write contract while tolerating that transient file lock.
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))
    return path


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    output: list[dict[str, Any]] = []
    for key_values, members in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        result = dict(zip(keys, key_values))
        result["case_count"] = len(members)
        for metric in AGGREGATE_METRICS:
            values = [float(row[metric]) for row in members if row.get(metric) is not None]
            if not values:
                continue
            result[f"{metric}__mean"] = statistics.fmean(values)
            result[f"{metric}__median"] = statistics.median(values)
            result[f"{metric}__std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
            result[f"{metric}__min"] = min(values)
            result[f"{metric}__max"] = max(values)
        output.append(result)
    return output


def _write_group_outputs(
    summary_dir: Path,
    successes: list[dict[str, Any]],
    height_rows: list[dict[str, Any]],
    statuses: list[dict[str, Any]],
) -> None:
    _write_rows(summary_dir / "all_cases.csv", successes, ("group_id", "site", "scene_id", "case_id"))
    _write_rows(summary_dir / "all_height_bins.csv", height_rows, ("group_id", "site", "scene_id", "case_id", "height_label"))
    _write_rows(summary_dir / "status.csv", statuses, ("group_id", "site", "scene_id", "case_id", "status", "reason"))
    _write_rows(summary_dir / "scene_summary.csv", _aggregate(successes, ("group_id", "site", "scene_id")), ("group_id", "site", "scene_id", "case_count"))
    _write_rows(summary_dir / "pair_summary.csv", _aggregate(successes, ("group_id", "site", "scene_id", "pair_id")), ("group_id", "site", "scene_id", "pair_id", "case_count"))
    _write_rows(summary_dir / "parameter_summary.csv", _aggregate(successes, ("group_id", "site", "measure", "window", "P1", "P2")), ("group_id", "site", "measure", "window", "P1", "P2", "case_count"))


def evaluate_group(
    *,
    group_dir: Path,
    gt_dir: Path,
    output_root: Path,
    workers: int,
    config: EvaluationConfig,
    resume: bool = False,
) -> dict[str, int]:
    group_id = group_dir.name
    site = _infer_site(group_id)
    reference_dsm = gt_dir / f"{site}_GT_DSM.tif"
    chm = gt_dir / f"{site}_CHM.tif"
    if not reference_dsm.exists() or not chm.exists():
        raise FileNotFoundError(f"missing GT DSM or CHM for {group_id}")
    lookup = _index_lookup(group_dir)
    dsm_paths = sorted(group_dir.rglob("dsm_utm.tif"))
    summary_dir = output_root / "group_csv" / group_id
    successes = _read_rows(summary_dir / "all_cases.csv") if resume else []
    height_rows = _read_rows(summary_dir / "all_height_bins.csv") if resume else []
    statuses = _read_rows(summary_dir / "status.csv") if resume else []
    completed_sources = {
        row.get("source_relative_path", "")
        for row in statuses
        if row.get("status") == "success"
        and row.get("metrics_csv")
        and row.get("difference_raw")
        and Path(row["metrics_csv"]).exists()
        and Path(row["difference_raw"]).exists()
    }
    if resume:
        successes = [
            row for row in successes
            if row.get("source_relative_path", "") in completed_sources
        ]
        height_rows = [
            row for row in height_rows
            if row.get("source_relative_path", "") in completed_sources
        ]
        statuses = [
            row for row in statuses
            if row.get("source_relative_path", "") in completed_sources
        ]

    tasks: list[BatchTask] = []
    for dsm_path in dsm_paths:
        scene_id, pair_id, match_id = _case_identity(group_dir, dsm_path)
        case_id = dsm_path.parent.name
        index_row = lookup.get((scene_id, pair_id, match_id))
        relative_path = str(dsm_path.relative_to(group_dir))
        metadata = _convert_metadata(index_row, relative_path)
        metadata.setdefault("pair_id", pair_id)
        metadata.setdefault("match_id", match_id)
        base_status = {
            "group_id": group_id,
            "site": site,
            "scene_id": scene_id,
            "pair_id": pair_id,
            "case_id": case_id,
            "match_id": match_id,
            "source_relative_path": relative_path,
        }
        if relative_path in completed_sources:
            continue
        if dsm_path.stat().st_size == 0:
            statuses.append({**base_status, "status": "skipped", "reason": "zero_size", "metrics_csv": "", "difference_raw": ""})
            continue
        tasks.append(BatchTask(
            group_id=group_id,
            site=site,
            scene_id=scene_id,
            case_id=case_id,
            generated_dsm=str(dsm_path.resolve()),
            reference_dsm=str(reference_dsm.resolve()),
            chm=str(chm.resolve()),
            output_root=str(output_root.resolve()),
            metadata=metadata,
            config=config,
        ))

    completed = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_task = {executor.submit(_run_task, task): task for task in tasks}
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                completed += 1
                try:
                    result = future.result()
                    successes.append(result["summary"])
                    height_rows.extend(result["height_rows"])
                    statuses.append(result["status"])
                except Exception as error:  # batch must record every failed input and continue
                    statuses.append({
                        "group_id": task.group_id,
                        "site": task.site,
                        "scene_id": task.scene_id,
                        "pair_id": task.metadata.get("pair_id"),
                        "case_id": task.case_id,
                        "match_id": task.metadata.get("match_id"),
                        "source_relative_path": task.metadata.get("source_relative_path"),
                        "status": "failed",
                        "reason": f"{type(error).__name__}: {error}",
                        "metrics_csv": "",
                        "difference_raw": "",
                    })
                if completed % 250 == 0 or completed == len(tasks):
                    print(f"[{group_id}] evaluated {completed}/{len(tasks)} valid DSMs", flush=True)
                    _write_group_outputs(summary_dir, successes, height_rows, statuses)
    _write_group_outputs(summary_dir, successes, height_rows, statuses)
    return {
        "discovered": len(dsm_paths),
        "success": len(successes),
        "failed": sum(row["status"] == "failed" for row in statuses),
        "zero_size": sum(row["reason"] == "zero_size" for row in statuses),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate every non-empty DSM under grouped data directories.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("evaluation_outputs"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--groups", nargs="*", help="optional group directory names")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse successful rows whose per-case artifacts still exist and evaluate only missing DSMs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("workers must be at least 1")
    gt_dir = args.data_root / "gt_data"
    requested = set(args.groups or [])
    groups = sorted(
        path for path in args.data_root.iterdir()
        if path.is_dir() and path.name != "gt_data" and (not requested or path.name in requested)
    )
    if requested - {path.name for path in groups}:
        missing = ", ".join(sorted(requested - {path.name for path in groups}))
        raise FileNotFoundError(f"requested data groups not found: {missing}")
    config = EvaluationConfig(make_plots=False, save_evaluation_masks=False)
    overall: dict[str, dict[str, int]] = {}
    for group in groups:
        print(f"Starting {group.name}", flush=True)
        overall[group.name] = evaluate_group(
            group_dir=group,
            gt_dir=gt_dir,
            output_root=args.output_root,
            workers=args.workers,
            config=config,
            resume=args.resume,
        )
        print(f"Finished {group.name}: {overall[group.name]}", flush=True)
    rows = [{"group_id": group_id, **counts} for group_id, counts in overall.items()]
    _write_rows(args.output_root / "group_csv" / "all_groups_status.csv", rows, ("group_id", "discovered", "success", "failed", "zero_size"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
