"""FSP-DSM command line."""

from __future__ import annotations

import argparse
import json

from .config import load
from .pipeline import plan, run, run_stage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fsp-dsm", description="FSP-DSM 0.2 tiled DSM pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "prepare", "engine", "mosaic", "qa", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        if name != "plan":
            command.add_argument("--scene-id")
            command.add_argument("--pair-id")
        if name == "run":
            command.add_argument("--stop-after", choices=("prepare", "engine", "mosaic"))
    arguments = parser.parse_args(argv)
    config = load(arguments.config)
    if arguments.command == "plan":
        result = plan(config)
    elif arguments.command == "run":
        result = run(config, scene_id=arguments.scene_id, pair_id=arguments.pair_id,
                     stop_after=arguments.stop_after)
    else:
        result = run_stage(config, arguments.command, scene_id=arguments.scene_id,
                           pair_id=arguments.pair_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("status") == "fail" else 0
