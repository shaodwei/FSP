"""Validated configuration model for FSP-DSM 0.2."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .provenance import digest

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _version_tuple(value: str) -> tuple[int, int, int]:
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", str(value))
    if match is None:
        raise ValueError(f"invalid engine.minimum_version: {value!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def _safe(value: Any, label: str) -> str:
    text = str(value)
    if SAFE_ID.fullmatch(text) is None:
        raise ValueError(f"{label} must be filesystem-safe: {text!r}")
    return text


def _path(root: Path, value: str | Path) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


@dataclass(frozen=True)
class View:
    id: str
    angle_deg: float
    source_image: Path | None = None
    source_rpc: Path | None = None


@dataclass(frozen=True)
class Crop:
    mode: str
    directory: Path
    command: tuple[str, ...] = ()
    config: Path | None = None
    left_image_name: str = "left.tif"
    right_image_name: str = "right.tif"
    left_rpc_name: str = "left_rpc.txt"
    right_rpc_name: str = "right_rpc.txt"


@dataclass(frozen=True)
class PairJob:
    id: str
    left: View
    right: View
    crop: Crop


@dataclass(frozen=True)
class Scene:
    id: str
    site: str
    views: tuple[View, ...]
    pairs: tuple[PairJob, ...]


@dataclass(frozen=True)
class PathMapping:
    host: Path
    engine: str


@dataclass(frozen=True)
class Engine:
    root: Path
    command: tuple[str, ...]
    interface: str
    minimum_version: str
    path_mappings: tuple[PathMapping, ...]
    env: dict[str, str]
    match: dict
    runtime: dict
    outputs: dict
    input_sampling: dict
    cores: dict


@dataclass(frozen=True)
class Config:
    path: Path
    root: Path
    output: Path
    engine: Engine
    scenes: tuple[Scene, ...]
    resolution_m: float = 1.0
    failure_policy: str = "preserve_nan"
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    def fingerprint(self) -> str:
        payload = dict(self.raw)
        payload["resolved_root"] = str(self.root)
        payload["resolved_output"] = str(self.output)
        return digest(payload)


def _view(document: dict, root: Path, scene_id: str) -> View:
    view_id = _safe(document["id"], f"scene {scene_id} view id")
    image = document.get("source_image")
    rpc = document.get("source_rpc")
    return View(view_id, float(document["angle_deg"]),
                _path(root, image) if image else None, _path(root, rpc) if rpc else None)


def _crop(document: dict, root: Path, pair_id: str) -> Crop:
    mode = str(document.get("mode", "existing")).lower()
    if mode not in {"existing", "external"}:
        raise ValueError(f"pair {pair_id}: crop.mode must be existing or external")
    directory = _path(root, document["directory"])
    command = document.get("command", [])
    if not isinstance(command, list) or any(not isinstance(item, str) or not item for item in command):
        raise ValueError(f"pair {pair_id}: crop.command must be a list of non-empty tokens")
    if mode == "external" and not command:
        raise ValueError(f"pair {pair_id}: external crop requires crop.command")
    config = document.get("config")
    names = document.get("assets", {})
    return Crop(mode, directory, tuple(command), _path(root, config) if config else None,
                str(names.get("left_image", "left.tif")),
                str(names.get("right_image", "right.tif")),
                str(names.get("left_rpc", "left_rpc.txt")),
                str(names.get("right_rpc", "right_rpc.txt")))


def load(path: str | Path) -> Config:
    config_path = Path(path).resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if str(document.get("product", "FSP-DSM")) != "FSP-DSM":
        raise ValueError("product must be FSP-DSM")
    root = _path(config_path.parent, document.get("root", "."))
    output = _path(root, document.get("output", "runs/fsp-dsm"))
    engine_doc = document.get("engine") or {}
    engine_root = _path(root, engine_doc["root"])
    command = engine_doc.get("command", [sys.executable, "-m", "fsp3d"])
    if not isinstance(command, list) or any(not isinstance(item, str) or not item for item in command):
        raise ValueError("engine.command must be a list of non-empty tokens")
    mappings = tuple(PathMapping(_path(root, item["host"]), str(item["engine"]).rstrip("/\\"))
                     for item in engine_doc.get("path_mappings", []))
    match = dict(engine_doc.get("match", {}))
    match_base = dict(match.get("base", {}))
    # FSP-3D 1.2.0 is the first supported engine for the shared, matcher-neutral
    # disparity-aware tiler.  Make the production-safe profile explicit in every
    # generated engine document while still allowing a deliberate override.
    match_base.setdefault("stereo_tile_profile", "balanced")
    match["base"] = match_base
    engine = Engine(
        root=engine_root,
        command=tuple(command),
        interface=str(engine_doc.get("interface", "fsp3d_run_v1")),
        minimum_version=str(engine_doc.get("minimum_version", "1.2.0")),
        path_mappings=mappings,
        env={str(key): str(value) for key, value in engine_doc.get("env", {}).items()},
        match=match,
        runtime=dict(engine_doc.get("runtime", {})),
        outputs=dict(engine_doc.get("outputs", {})),
        input_sampling=dict(engine_doc.get("input_sampling", {})),
        cores=dict(engine_doc.get("cores", {})),
    )
    if engine.interface != "fsp3d_run_v1":
        raise ValueError("FSP-DSM 0.2 supports engine.interface=fsp3d_run_v1")
    match_base = engine.match.get("base", {})
    if not isinstance(match_base, dict):
        raise ValueError("engine.match.base must be a mapping")
    if match_base.get("stereo_tile_profile") is not None \
            and _version_tuple(engine.minimum_version) < (1, 2, 0):
        raise ValueError(
            "engine.match.base.stereo_tile_profile requires "
            "engine.minimum_version >= 1.2.0")
    scenes = []
    seen_scenes: set[str] = set()
    for scene_doc in document.get("scenes", []):
        scene_id = _safe(scene_doc["id"], "scene id")
        if scene_id in seen_scenes:
            raise ValueError(f"duplicate scene id: {scene_id}")
        seen_scenes.add(scene_id)
        views = tuple(_view(item, root, scene_id) for item in scene_doc.get("views", []))
        by_id = {item.id: item for item in views}
        if len(by_id) != len(views) or len(views) < 2:
            raise ValueError(f"scene {scene_id} requires at least two unique views")
        pairs = []
        seen_pairs: set[str] = set()
        for pair_doc in scene_doc.get("pairs", []):
            view_ids = pair_doc.get("views", [])
            if not isinstance(view_ids, list) or len(view_ids) != 2 or any(item not in by_id for item in view_ids):
                raise ValueError(f"scene {scene_id}: pair.views must name two declared views")
            ordered = sorted((by_id[view_ids[0]], by_id[view_ids[1]]), key=lambda item: (item.angle_deg, item.id))
            if ordered[0].angle_deg == ordered[1].angle_deg:
                raise ValueError(f"scene {scene_id}: zero-baseline pair is not allowed")
            pair_id = _safe(pair_doc.get("id", f"{ordered[0].id}__{ordered[1].id}"), "pair id")
            expected = f"{ordered[0].id}__{ordered[1].id}"
            if pair_id != expected:
                raise ValueError(f"pair id must follow angle order and equal {expected!r}")
            if pair_id in seen_pairs:
                raise ValueError(f"scene {scene_id}: duplicate pair id {pair_id}")
            seen_pairs.add(pair_id)
            pairs.append(PairJob(pair_id, ordered[0], ordered[1],
                                 _crop(pair_doc["crop"], root, pair_id)))
        if not pairs:
            raise ValueError(f"scene {scene_id} requires at least one pair job")
        scenes.append(Scene(scene_id, str(scene_doc.get("site", scene_id)), views, tuple(pairs)))
    if not scenes:
        raise ValueError("configuration requires at least one scene")
    resolution = float(document.get("mosaic", {}).get("resolution_m", 1.0))
    if resolution <= 0:
        raise ValueError("mosaic.resolution_m must be positive")
    failure_policy = str(document.get("failure_policy", "preserve_nan"))
    if failure_policy != "preserve_nan":
        raise ValueError("FSP-DSM 0.2 only supports failure_policy=preserve_nan")
    return Config(config_path, root, output, engine, tuple(scenes), resolution,
                  failure_policy, document)
