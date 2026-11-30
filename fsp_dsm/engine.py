"""Versioned subprocess adapter for the FSP-3D run-v1 contract."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from time import perf_counter

import yaml

from .config import Config, PairJob
from .inputs import Tile
from .provenance import digest, stage_document, write_json


def _version_tuple(value: str) -> tuple[int, ...]:
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", value)
    if match is None:
        raise ValueError(f"invalid semantic version: {value}")
    return tuple(int(item or 0) for item in match.groups())


def engine_version(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"(?m)^version\s*=\s*[\"']([^\"']+)", text)
    if match is None:
        raise ValueError(f"cannot read FSP-3D version from {root / 'pyproject.toml'}")
    return match.group(1)


class PathMapper:
    def __init__(self, mappings):
        self.mappings = tuple(sorted(mappings, key=lambda item: len(str(item.host)), reverse=True))

    def to_engine(self, path: Path) -> str:
        resolved = path.resolve()
        for mapping in self.mappings:
            try:
                relative = resolved.relative_to(mapping.host)
            except ValueError:
                continue
            return str(PurePosixPath(mapping.engine, *relative.parts))
        return str(resolved)

    def to_host(self, value: str | Path) -> Path:
        text = str(value).replace("\\", "/")
        for mapping in self.mappings:
            prefix = mapping.engine.replace("\\", "/").rstrip("/")
            if text == prefix or text.startswith(prefix + "/"):
                relative = text[len(prefix):].lstrip("/").split("/") if text != prefix else []
                return mapping.host.joinpath(*relative)
        return Path(value)


def _mapped_cores(config: Config, mapper: PathMapper) -> dict:
    result = {}
    for key, value in config.engine.cores.items():
        candidate = Path(value)
        result[key] = mapper.to_engine(candidate if candidate.is_absolute()
                                       else config.engine.root / candidate)
    return result


def engine_region_id(grid_id: str) -> str:
    """Return an FSP-3D-safe opaque region key without losing grid identity."""
    return f"tile_{digest({'grid_id': grid_id})}"


def write_engine_config(config: Config, pair: PairJob, tiles: list[Tile], path: Path,
                        engine_output: Path, *, site: str | None = None) -> dict:
    mapper = PathMapper(config.engine.path_mappings)
    document = {
        "root": mapper.to_engine(config.engine.root),
        "regions": [{
            "id": engine_region_id(tile.id),
            "site": site or pair.id,
            "views": [
                {"id": pair.left.id, "angle_deg": pair.left.angle_deg,
                 "image": mapper.to_engine(tile.left_image), "rpc": mapper.to_engine(tile.left_rpc)},
                {"id": pair.right.id, "angle_deg": pair.right.angle_deg,
                 "image": mapper.to_engine(tile.right_image), "rpc": mapper.to_engine(tile.right_rpc)},
            ],
        } for tile in tiles],
        "pairing": {"allowed_pair_ids": [pair.id]},
        "match": config.engine.match,
        "runtime": {**config.engine.runtime, "resolution_m": config.resolution_m},
        "outputs": {**config.engine.outputs,
                    "epipolar_cache": mapper.to_engine(engine_output.parent / "epipolar_cache")},
        "input_sampling": config.engine.input_sampling,
    }
    cores = _mapped_cores(config, mapper)
    if cores:
        document["cores"] = cores
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return document


def run(config: Config, pair: PairJob, tiles: list[Tile], output: Path,
        *, site: str | None = None) -> dict:
    started = perf_counter()
    version = engine_version(config.engine.root)
    if _version_tuple(version) < _version_tuple(config.engine.minimum_version):
        raise RuntimeError(f"FSP-3D {version} is older than required {config.engine.minimum_version}")
    mapper = PathMapper(config.engine.path_mappings)
    engine_config_path = output / "engine_config.yaml"
    engine_output = output / "run"
    document = write_engine_config(config, pair, tiles, engine_config_path, engine_output,
                                   site=site)
    tile_map_path = output / "tile_map.json"
    write_json(tile_map_path, {engine_region_id(tile.id): tile.id for tile in tiles})
    command = [item.format(engine_root=mapper.to_engine(config.engine.root))
               for item in config.engine.command]
    command.extend(["run", "--config", mapper.to_engine(engine_config_path),
                    "--output", mapper.to_engine(engine_output)])
    environment = os.environ.copy()
    environment.update({key: value.format(engine_root=mapper.to_engine(config.engine.root))
                        for key, value in config.engine.env.items()})
    completed = subprocess.run(command, cwd=config.engine.root, env=environment,
                               check=False, shell=False)
    run_path = engine_output / "run.json"
    if not run_path.is_file():
        raise RuntimeError(f"FSP-3D did not write {run_path}; exit={completed.returncode}")
    summary = json.loads(run_path.read_text(encoding="utf-8"))
    if completed.returncode not in (0, 1):
        raise RuntimeError(f"FSP-3D process failed with exit code {completed.returncode}")
    if summary.get("status") not in {"pass", "partial"}:
        raise RuntimeError(f"FSP-3D run did not reach a terminal status: {summary.get('status')!r}")
    status = "pass" if summary.get("status") == "pass" else "partial"
    manifest = stage_document(
        stage="engine", status=status, started=started,
        inputs={"tile_count": len(tiles), "pair_id": pair.id,
                "engine_config_fingerprint": digest(document)},
        parameters={"interface": config.engine.interface, "engine_version": version,
                    "minimum_version": config.engine.minimum_version,
                    "command": command},
        checks={"run_json_exists": True, "process_exit_code": completed.returncode,
                "engine_status": summary.get("status")},
        outputs={"engine_config": str(engine_config_path), "run": str(run_path),
                 "tile_map": str(tile_map_path)},
    )
    write_json(output / "stage.json", manifest)
    return summary
