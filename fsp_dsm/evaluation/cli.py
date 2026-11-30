from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import EdgeConfig, EvaluationConfig, GrossErrorConfig
from .evaluator import evaluate_scene


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one generated DSM over CHM-defined vegetation."
    )
    parser.add_argument("--generated-dsm", required=True, type=Path)
    parser.add_argument("--reference-dsm", required=True, type=Path)
    parser.add_argument("--chm", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--site")
    parser.add_argument("--group-id")
    parser.add_argument("--scene-id")
    parser.add_argument("--case-id")
    parser.add_argument("--vegetation-threshold-m", type=float, default=2.0)
    parser.add_argument("--source-border-pixels", type=int, default=84)
    parser.add_argument("--source-gsd-m", type=float, default=0.5)
    parser.add_argument("--gross-error-multiplier", type=float, default=3.0)
    parser.add_argument("--completeness-threshold-m", type=float, default=3.0)
    parser.add_argument("--plots", action="store_true", help="write per-scene PNG quality-control plots")
    parser.add_argument("--save-masks", action="store_true", help="write the multi-band evaluation mask")
    parser.add_argument("--force-recompute-difference", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    height_edges = tuple(
        [args.vegetation_threshold_m]
        + [value for value in (5.0, 10.0, 15.0, 20.0, 30.0) if value > args.vegetation_threshold_m]
    )
    config = EvaluationConfig(
        vegetation_threshold_m=args.vegetation_threshold_m,
        edge=EdgeConfig(args.source_border_pixels, args.source_gsd_m),
        gross_error=GrossErrorConfig(args.gross_error_multiplier),
        completeness_threshold_m=args.completeness_threshold_m,
        height_bin_edges_m=height_edges,
        make_plots=args.plots,
        save_evaluation_masks=args.save_masks,
    )
    result = evaluate_scene(
        generated_dsm=args.generated_dsm,
        reference_dsm=args.reference_dsm,
        chm=args.chm,
        output_root=args.output_root,
        site=args.site,
        group_id=args.group_id,
        scene_id=args.scene_id,
        case_id=args.case_id,
        config=config,
        force_recompute_difference=args.force_recompute_difference,
    )
    print(json.dumps({
        "output_dir": str(result.output_dir.resolve()),
        "metrics_json": str(result.metrics_json.resolve()),
        "difference_raster": str(result.difference_raster.resolve()),
        "difference_cache_reused": result.difference_cache_reused,
        "summary": result.summary,
    }, ensure_ascii=False, indent=2))
    return 0
