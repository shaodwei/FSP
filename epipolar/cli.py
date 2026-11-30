"""CLI entry point for Stage 1 pure-RPC epipolar rectification (`fsp epipolar`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import rectify_pair


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fsp epipolar",
        description="Stage 1: Pure-RPC epipolar rectification for a satellite stereo pair.",
    )
    parser.add_argument(
        "--pair-dir",
        type=Path,
        required=True,
        help="Input directory containing left.tif, right.tif, left_rpc.txt, and right_rpc.txt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for rectified imagery, masks, curve parameters, and QA report.",
    )
    parser.add_argument(
        "--dem",
        type=Path,
        default=None,
        help="Optional DEM GeoTIFF path (defaults to RPC mean height or pair-local DEM discovery).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = rectify_pair(args.pair_dir, args.output, dem_path=args.dem)
    print(f"Rectified pair written to: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
