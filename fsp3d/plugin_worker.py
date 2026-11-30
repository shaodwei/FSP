"""Isolated CUDA worker for one FSP-3D PyTorch model plugin."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .plugin_runtime import (
    PluginSpec, disparity_aware_predict, fixed_window_predict, tiled_predict)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one isolated FSP-3D DL plugin")
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tile-core", type=int, default=0)
    parser.add_argument("--tile-context", type=int, default=160)
    parser.add_argument("--fixed-window", type=int, default=0)
    parser.add_argument("--fixed-stride", type=int, default=512)
    parser.add_argument("--fixed-guard", type=int, default=128)
    parser.add_argument(
        "--fixed-padding", choices=("reflect", "replicate", "constant"),
        default="reflect")
    parser.add_argument("--fixed-merge", choices=("hard", "feather"), default="feather")
    parser.add_argument("--fixed-inference-scale", type=float, default=1.0)
    parser.add_argument("--stereo-tile-window", type=int, default=0)
    parser.add_argument("--stereo-tile-core", type=int, default=512)
    parser.add_argument("--stereo-tile-stride", type=int, default=256)
    parser.add_argument("--stereo-tile-reserve", type=int, default=64)
    parser.add_argument("--stereo-tile-feather-pixels", type=int, default=128)
    parser.add_argument(
        "--stereo-tile-padding", choices=("reflect", "replicate", "constant"),
        default="reflect")
    parser.add_argument(
        "--stereo-tile-merge", choices=("hard", "feather"), default="feather")
    parser.add_argument("--disparity-min", type=float, default=-48.0)
    parser.add_argument("--disparity-max", type=float, default=48.0)
    parser.add_argument(
        "--diagnostic-edge-band", type=int, default=0,
        help="Diagnostic distance-bin width for adjacent fixed-window comparisons")
    parser.add_argument(
        "--preprocess-statistics", type=Path,
        help="Recorded fixed input statistics for a controlled invariance experiment")
    parser.add_argument(
        "--diagnostic-invalid-fill", type=float,
        help="Diagnostic-only model input fill; never changes the output mask")
    args = parser.parse_args(argv)

    os.environ.setdefault("XFORMERS_DISABLED", "1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the PyTorch plugin runtime")
    torch.manual_seed(20260817)
    torch.cuda.manual_seed_all(20260817)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    spec = PluginSpec.load(args.plugin)
    actual_sha = spec.validate()
    with np.load(args.input, allow_pickle=False) as payload:
        left = payload["left"]
        right = payload["right"]
        left_valid = payload["left_valid"].astype(bool, copy=False)
        right_valid = payload["right_valid"].astype(bool, copy=False)
    if left.shape != right.shape or left.shape != left_valid.shape \
            or left.shape != right_valid.shape:
        raise ValueError("plugin input arrays have inconsistent shapes")

    timings: dict[str, float] = {}
    started = perf_counter()
    adapter = spec.instantiate()
    adapter.load()
    preprocess_statistics = None
    if args.preprocess_statistics is not None:
        preprocess_statistics = json.loads(
            args.preprocess_statistics.read_text(encoding="utf-8"))
        configure = getattr(adapter, "configure_preprocessing", None)
        if configure is None:
            raise ValueError(
                f"plugin {spec.name} does not accept fixed preprocessing statistics")
        configure(preprocess_statistics)
    if args.diagnostic_invalid_fill is not None:
        configure_fill = getattr(adapter, "configure_invalid_fill", None)
        if configure_fill is None:
            raise ValueError(f"plugin {spec.name} does not accept an invalid fill override")
        configure_fill(args.diagnostic_invalid_fill)
    timings["load"] = perf_counter() - started
    started = perf_counter()
    prepared = adapter.prepare(left, right, left_valid, right_valid)
    timings["prepare"] = perf_counter() - started
    torch.cuda.synchronize()
    started = perf_counter()
    fixed_window_report = None
    stereo_tile_report = None
    if args.stereo_tile_window:
        if args.tile_core or args.fixed_window:
            raise ValueError(
                "disparity-aware stereo tiling and legacy tiling are mutually exclusive")
        prediction, stereo_tile_report, _ = disparity_aware_predict(
            adapter, prepared, left.shape[0], left.shape[1],
            window=args.stereo_tile_window, core=args.stereo_tile_core,
            stride=args.stereo_tile_stride, reserve=args.stereo_tile_reserve,
            feather_pixels=args.stereo_tile_feather_pixels,
            disparity_min=args.disparity_min, disparity_max=args.disparity_max,
            padding=args.stereo_tile_padding, merge=args.stereo_tile_merge,
            inference_scale=args.fixed_inference_scale,
            diagnostic_valid=left_valid & right_valid)
    elif args.fixed_window:
        if args.tile_core:
            raise ValueError("fixed-window and legacy tile-core modes are mutually exclusive")
        prediction, fixed_window_report, _ = fixed_window_predict(
            adapter, prepared, left.shape[0], left.shape[1],
            window=args.fixed_window, stride=args.fixed_stride,
            guard=args.fixed_guard, padding=args.fixed_padding,
            merge=args.fixed_merge, inference_scale=args.fixed_inference_scale,
            edge_diagnostic_band=args.diagnostic_edge_band,
            diagnostic_valid=left_valid & right_valid)
    else:
        prediction = tiled_predict(
            adapter, prepared, left.shape[0], left.shape[1],
            args.tile_core, args.tile_context)
    torch.cuda.synchronize()
    timings["inference"] = perf_counter() - started
    if prediction.shape != left.shape or not np.isfinite(prediction).all():
        raise RuntimeError(
            f"plugin produced an invalid disparity field: {prediction.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, prediction.astype(np.float32, copy=False), allow_pickle=False)
    timings["total"] = sum(timings.values())
    report = {
        "plugin_name": spec.name,
        "plugin_version": spec.version,
        "plugin_root": str(spec.root),
        "checkpoint": str(spec.checkpoint),
        "checkpoint_sha256": actual_sha,
        "adapter_disparity_range": [float(adapter.min_disp), float(adapter.max_disp)],
        "tile_core": int(args.tile_core),
        "tile_context": int(args.tile_context) if args.tile_core else 0,
        "fixed_window": fixed_window_report,
        "stereo_tiling": stereo_tile_report,
        "preprocess_statistics": preprocess_statistics,
        "diagnostic_invalid_fill": args.diagnostic_invalid_fill,
        "plugin_metadata": spec.metadata,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "timings_seconds": timings,
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
