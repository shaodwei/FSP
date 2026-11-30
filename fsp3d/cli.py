"""FSP-3D CLI: plan and run pairwise 3D stereo reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import config as configuration

# BLAS pools must be pinned before NumPy is imported, and this package's array
# work is elementwise: a parallel BLAS would only nest inside the worker pool.
# Set them here rather than in a launcher so any entry point is covered, and
# leave anything the operator already chose alone.
for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")


def _plan(arguments) -> int:
    config = configuration.load(arguments.config, threads=arguments.threads,
                                target_resolution_m=arguments.target_resolution_m)
    workers, share = config.runtime.split(len(config.pairs) * len(config.variants))
    print(f"pairs      {len(config.pairs)} accepted, {len(config.rejected_pairs)} rejected")
    for pair in config.pairs:
        print(f"  {pair.key}  convergence={pair.convergence_angle_deg}deg")
    print(f"matcher    {config.match_backend}")
    print(f"variants   {len(config.variants)}")
    for variant in config.variants:
        print(f"  {variant.match_id}  {variant.backend}:{variant.name}")
    print(f"jobs       {len(config.pairs) * len(config.variants)} DSMs")
    print(f"runtime    budget={config.runtime.budget()} workers={workers} "
          f"threads_per_worker={share}")
    print(f"sampling   {config.input_sampling.source_resolution_m:g}m -> "
          f"{config.input_sampling.target_resolution_m:g}m "
          f"({config.input_sampling.resampling}, scale="
          f"{config.input_sampling.scale_factor:g})")
    ranges = sorted({(variant.parameters["disparity_min"],
                      variant.parameters["disparity_max"])
                     for variant in config.variants})
    print(f"disparity  effective search range(s): {ranges}")
    if config.input_sampling.match_padding_pixels:
        from .pipeline import resolve_match_padding
        pixels, details = resolve_match_padding(config)
        print(f"padding    black invalid border={pixels}px each side "
              f"({details['mode']}; cropped before triangulation)")
    print(f"outputs    dsm=always disparity={config.outputs.disparity} "
          f"point_cloud={config.outputs.point_cloud}")
    return 0


def _run(arguments) -> int:
    from . import pipeline
    config = configuration.load(arguments.config, threads=arguments.threads,
                                target_resolution_m=arguments.target_resolution_m)
    summary = pipeline.run(config, Path(arguments.output).resolve(),
                           pair_id=arguments.pair_id)
    counts = summary["counts"]
    print(f"\n{summary['status']}: {counts['pass']}/{counts['expected']} DSMs in "
          f"{summary['timings_seconds']['total']:.2f}s")
    return 0 if summary["status"] == "pass" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fsp3d", description="RPC dense matching to UTM DSM, one process, one pass")
    parser.add_argument("--threads", type=int, help="total thread budget (default: all cores)")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="show the pairs, variants and thread split")
    plan.add_argument("--config", required=True)
    plan.add_argument("--target-resolution-m", type=float,
                      help="override input_sampling.target_resolution_m")
    plan.set_defaults(handler=_plan)

    run = commands.add_parser("run", help="produce every requested DSM")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--target-resolution-m", type=float,
                     help="override input_sampling.target_resolution_m")
    run.add_argument("--pair-id", help="restrict the run to one planned pair")
    run.set_defaults(handler=_run)


    arguments = parser.parse_args(argv)
    return arguments.handler(arguments)


if __name__ == "__main__":
    sys.exit(main())
