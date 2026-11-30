"""Unified CLI entry point for the 3-stage Forest Surface Pipeline (`fsp`).

Stages:
  fsp epipolar ...  -> Pure-RPC epipolar rectification (`epipolar.cli`)
  fsp 3d ...        -> Pairwise stereo matching & 3D DSM reconstruction (`fsp3d.cli`)
  fsp dsm ...       -> Tiled geographic strip mosaicking (`fsp_dsm.cli`)
  fsp eval ...      -> Canopy DSM RMSE + W3R accuracy evaluation (`fsp_dsm.evaluation.cli`)
"""

from __future__ import annotations

import sys


USAGE = """usage: fsp <stage> [args...]

Forest Surface Pipeline (FSP) stages:
  epipolar   Stage 1: Pure-RPC epipolar rectification
  3d         Stage 2: Pairwise stereo matching, RPC triangulation & 1 m DSM
  dsm        Stage 3: Overlapping geographic tiling & core-only UTM mosaicking
  eval       Evaluation: Canopy DSM RMSE (3x gate) & W3R accuracy protocol
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(USAGE.strip())
        return 0
    stage, rest = args[0].lower(), args[1:]
    if stage == "epipolar":
        from epipolar.cli import main as epipolar_main
        return int(epipolar_main(rest) or 0)
    if stage in {"3d", "fsp3d"}:
        from fsp3d.cli import main as fsp3d_main
        return int(fsp3d_main(rest) or 0)
    if stage in {"dsm", "fsp-dsm"}:
        from fsp_dsm.cli import main as dsm_main
        return int(dsm_main(rest) or 0)
    if stage in {"eval", "evaluate"}:
        from fsp_dsm.evaluation.cli import main as eval_main
        return int(eval_main(rest) or 0)
    print(f"Unknown stage: {stage!r}\n\n{USAGE.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
