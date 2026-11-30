"""Configuration, pair planning, and dense-matching variant expansion.

One YAML file describes everything: which views to pair, which MGM parameter
combinations to run, how many threads to use, and what to keep on disk.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from typing import Any

import yaml

MEASURES = ("census", "ncc", "mi", "ad")
MATCH_BACKENDS = ("mgm", "dl")
STEREO_TILING_PARAMETERS = frozenset({
    "stereo_tile_profile", "stereo_tile_window", "stereo_tile_core", "stereo_tile_stride",
    "stereo_tile_reserve", "stereo_tile_feather_pixels", "stereo_tile_padding",
    "stereo_tile_merge",
})
MGM_PARAMETERS = frozenset({
    "measure", "P1", "P2", "window", "directions", "subpixel", "prefilter",
    "truncDist", "TSGM", "TSGM_ITER", "TSGM_FIX_OVERCOUNT", "MEDIAN",
    "TESTLRRL", "TESTLRRL_TAU", "NCC_EXACT", "disparity_min", "disparity_max",
    "input_format",
}) | STEREO_TILING_PARAMETERS
DL_PARAMETERS = frozenset({
    "model", "device", "input_size", "resize_mode", "disparity_min",
    "disparity_max", "tile_core", "tile_context", "plugin_version",
    "checkpoint_sha256", "fixed_window", "fixed_stride", "fixed_guard",
    "fixed_padding", "fixed_merge", "fixed_inference_scale",
}) | STEREO_TILING_PARAMETERS
PARAMETERS_BY_BACKEND = {"mgm": MGM_PARAMETERS, "dl": DL_PARAMETERS}
MGM_PLANNING_PARAMETERS = frozenset({"P2_P1_ratio"})
BASE_PARAMETERS = {
    "disparity_min": -48, "disparity_max": 48, "P1": 4, "P2": 128,
    "measure": "census", "window": 7, "subpixel": "vfit",
    "TSGM": 2, "TESTLRRL": 1, "TESTLRRL_TAU": 2, "input_format": "float32",
}
DL_BASE_PARAMETERS = {
    "model": "hmsm", "device": "auto", "input_size": 1024,
    "resize_mode": "longest_side", "disparity_min": -48,
    "disparity_max": 48, "tile_core": 0, "tile_context": 160,
    "plugin_version": None, "checkpoint_sha256": None, "fixed_window": 0,
    "fixed_stride": 512, "fixed_guard": 128, "fixed_padding": "reflect",
    "fixed_merge": "feather",
}
# Only these appear in a variant directory name; the match id carries the rest.
NAME_ORDER = ("measure", "window", "P1", "P2", "subpixel", "prefilter", "truncDist",
              "directions", "TSGM", "TSGM_ITER", "TSGM_FIX_OVERCOUNT", "MEDIAN",
              "TESTLRRL", "TESTLRRL_TAU", "NCC_EXACT", "disparity_min",
              "disparity_max", "input_format", "stereo_tile_profile")
NAME_TOKENS = {"measure": "cost", "window": "win", "directions": "dirs",
               "disparity_min": "dmin", "disparity_max": "dmax",
               "input_size": "size"}
DL_NAME_ORDER = ("model", "device", "input_size", "resize_mode",
                 "tile_core", "tile_context", "fixed_window", "fixed_stride",
                 "fixed_guard", "fixed_padding", "fixed_merge", "disparity_min",
                 "disparity_max", "fixed_inference_scale", "stereo_tile_profile", "stereo_tile_window",
                 "stereo_tile_core", "stereo_tile_stride", "stereo_tile_reserve",
                 "stereo_tile_feather_pixels", "stereo_tile_padding", "stereo_tile_merge")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("._-")
    if not text:
        raise ValueError(f"identifier has no filesystem-safe characters: {value!r}")
    return text


# --------------------------------------------------------------------------- #
# Restricted arithmetic for derived parameters (e.g. P2: "P1 * 16")
# --------------------------------------------------------------------------- #

_ALLOWED_NODES = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.UnaryOp,
                  ast.UAdd, ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div)
_OPERATIONS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def evaluate_expression(expression: str, values: dict[str, Any]) -> int | float:
    """Evaluate `expression` over `values` allowing only names, numbers and + - * /."""
    if not isinstance(expression, str):
        raise ValueError("derived expressions must be strings")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid derived expression: {expression!r}") from exc
    if any(not isinstance(node, _ALLOWED_NODES) for node in ast.walk(tree)):
        raise ValueError("derived expressions allow only names, numbers and + - * /")

    def visit(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("derived expressions accept only numeric constants")
            return Decimal(str(node.value))
        if isinstance(node, ast.Name):
            value = values.get(node.id)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"derived expression needs a numeric {node.id}")
            return Decimal(str(value))
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        left, right = visit(node.left), visit(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("division by zero in derived expression")
        return _OPERATIONS[type(node.op)](left, right)

    result = visit(tree)
    if not result.is_finite():
        raise ValueError("derived expression produced a non-finite value")
    return int(result) if result == result.to_integral_value() else float(result)


# --------------------------------------------------------------------------- #
# MGM parameter validation
# --------------------------------------------------------------------------- #

def validate_parameters(parameters: dict, *, backend: str = "mgm") -> dict:
    """Normalize and check one complete effective matcher parameter set."""
    if backend not in MATCH_BACKENDS:
        raise ValueError(f"unsupported match backend: {backend}")
    unknown = set(parameters) - PARAMETERS_BY_BACKEND[backend]
    if unknown:
        raise ValueError(
            f"unknown {backend} matcher parameter(s): {', '.join(sorted(unknown))}")
    result = dict(parameters)
    if float(result.get("disparity_min", -48)) >= float(result.get("disparity_max", 48)):
        raise ValueError("disparity_min must be less than disparity_max")
    profile = result.get("stereo_tile_profile")
    if profile is not None:
        from .stereo_tiling import resolve_stereo_tiling_profile
        concrete_names = STEREO_TILING_PARAMETERS - {"stereo_tile_profile"}
        supplied = sorted(concrete_names & result.keys())
        if supplied:
            raise ValueError(
                "stereo_tile_profile cannot be combined with concrete stereo tiling "
                f"parameters: {supplied}")
        normalized = str(profile).strip().lower().replace("-", "_")
        aliases = {"precision": "accuracy_first", "full_precision": "accuracy_first"}
        normalized = aliases.get(normalized, normalized)
        result["stereo_tile_profile"] = normalized
        result.update(resolve_stereo_tiling_profile(normalized))
    stereo_window = result.get("stereo_tile_window", 0)
    if isinstance(stereo_window, bool) or int(stereo_window) != stereo_window \
            or int(stereo_window) < 0:
        raise ValueError("stereo_tile_window must be a non-negative integer")
    if stereo_window:
        from .stereo_tiling import StereoTilePlan
        stereo_values = {
            "window": int(stereo_window),
            "core": result.get("stereo_tile_core", 512),
            "stride": result.get("stereo_tile_stride", 256),
            "reserve": result.get("stereo_tile_reserve", 64),
            "feather_pixels": result.get(
                "stereo_tile_feather_pixels", min(128, int(result.get("stereo_tile_core", 512)))),
            "disparity_min": result.get("disparity_min", -48),
            "disparity_max": result.get("disparity_max", 48),
            "padding": str(result.get("stereo_tile_padding", "reflect")).lower(),
            "merge": str(result.get("stereo_tile_merge", "feather")).lower(),
        }
        # Shape only affects the grid; this small probe validates all geometry.
        StereoTilePlan.build((1024, 1024), **stereo_values)
        result.update({
            "stereo_tile_window": stereo_values["window"],
            "stereo_tile_core": int(stereo_values["core"]),
            "stereo_tile_stride": int(stereo_values["stride"]),
            "stereo_tile_reserve": int(stereo_values["reserve"]),
            "stereo_tile_feather_pixels": int(stereo_values["feather_pixels"]),
            "stereo_tile_padding": stereo_values["padding"],
            "stereo_tile_merge": stereo_values["merge"],
        })
    if backend == "dl":
        model = str(result.get("model", "hmsm")).lower()
        if not model or re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", model) is None:
            raise ValueError("DL model must be a non-empty filesystem-safe identifier")
        result["model"] = model
        device = str(result.get("device", "auto")).lower()
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("DL device must be auto, cpu, or cuda")
        result["device"] = device
        resize_mode = str(result.get("resize_mode", "longest_side")).lower()
        if resize_mode not in {"longest_side", "none"}:
            raise ValueError("DL resize_mode must be longest_side or none")
        result["resize_mode"] = resize_mode
        if resize_mode == "none":
            result["input_size"] = None
        else:
            input_size = result.get("input_size", 1024)
            if (not isinstance(input_size, (int, float)) or isinstance(input_size, bool)
                    or int(input_size) != input_size
                    or int(input_size) < 128 or int(input_size) % 64):
                raise ValueError(
                    "DL input_size must be an integer >= 128 and divisible by 64")
            result["input_size"] = int(input_size)
        if float(result.get("disparity_min", -48)) >= float(
                result.get("disparity_max", 48)):
            raise ValueError("disparity_min must be less than disparity_max")
        for name in ("tile_core", "tile_context"):
            value = result.get(name, 0 if name == "tile_core" else 160)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or int(value) != value or int(value) < 0):
                raise ValueError(f"DL {name} must be a non-negative integer")
            result[name] = int(value)
        for name, default in (("fixed_window", 0), ("fixed_stride", 512),
                              ("fixed_guard", 128)):
            value = result.get(name, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or int(value) != value or int(value) < 0):
                raise ValueError(f"DL {name} must be a non-negative integer")
            result[name] = int(value)
        padding = str(result.get("fixed_padding", "reflect")).lower()
        if padding not in {"reflect", "replicate", "constant"}:
            raise ValueError("DL fixed_padding must be reflect, replicate, or constant")
        result["fixed_padding"] = padding
        merge = str(result.get("fixed_merge", "feather")).lower()
        if merge not in {"hard", "feather"}:
            raise ValueError("DL fixed_merge must be hard or feather")
        result["fixed_merge"] = merge
        if "fixed_inference_scale" in result:
            scale = float(result["fixed_inference_scale"])
            if not math.isfinite(scale) or not 0 < scale <= 1:
                raise ValueError("DL fixed_inference_scale must be in (0, 1]")
            inference_window = result["fixed_window"] or int(stereo_window)
            if not inference_window:
                raise ValueError(
                    "DL fixed_inference_scale requires fixed-window or stereo tiling")
            scaled_side = int(round(inference_window * scale))
            if scaled_side < 128 or scaled_side % 64:
                raise ValueError(
                    "DL scaled fixed-window side must be at least 128 and divisible by 64")
            result["fixed_inference_scale"] = scale
        if result["fixed_window"]:
            if result["tile_core"]:
                raise ValueError("DL fixed_window and tile_core modes are mutually exclusive")
            if result["fixed_window"] < 128 or result["fixed_window"] % 64:
                raise ValueError("DL fixed_window must be at least 128 and divisible by 64")
            if not 0 < result["fixed_stride"] < result["fixed_window"]:
                raise ValueError("DL fixed_stride must be positive and smaller than fixed_window")
            if result["fixed_window"] - result["fixed_stride"] <= 2 * result["fixed_guard"]:
                raise ValueError(
                    "DL fixed-window overlap must be greater than twice fixed_guard")
        if stereo_window and (result["fixed_window"] or result["tile_core"]):
            raise ValueError(
                "DL disparity-aware stereo tiling is mutually exclusive with legacy tiling")
        if result["tile_core"] and result["tile_context"] < max(
                abs(float(result.get("disparity_min", -48))),
                abs(float(result.get("disparity_max", 48)))):
            raise ValueError(
                "DL tile_context must cover the configured disparity range")
        version = result.get("plugin_version")
        if version is not None:
            version = str(version).strip()
            if not version:
                raise ValueError("DL plugin_version must be non-empty or null")
            result["plugin_version"] = version
        checkpoint = result.get("checkpoint_sha256")
        if checkpoint is not None:
            checkpoint = str(checkpoint).lower()
            if re.fullmatch(r"[0-9a-f]{64}", checkpoint) is None:
                raise ValueError("DL checkpoint_sha256 must contain 64 hexadecimal characters")
            result["checkpoint_sha256"] = checkpoint
        return result

    measure = str(result.get("measure", "census")).lower()
    if measure not in MEASURES:
        raise ValueError(f"unsupported MGM measure: {measure}")
    result["measure"] = measure
    # window is a Census/NCC support size; MI and AD have no window.
    if measure in {"mi", "ad"}:
        result["window"] = None
    elif result.get("window") is not None:
        window = result["window"]
        if isinstance(window, bool) or int(window) != window or window <= 0 or window % 2 == 0:
            raise ValueError("window must be a positive odd integer for census/ncc")
        result["window"] = int(window)
    if measure != "ncc":
        if "NCC_EXACT" in result:
            result["NCC_EXACT"] = None
    elif result.get("NCC_EXACT") not in (None, 0, 1):
        raise ValueError("NCC_EXACT must be 0 or 1 for ncc")
    for name in ("P1", "P2"):
        if name in result and (isinstance(result[name], bool) or float(result[name]) <= 0):
            raise ValueError(f"{name} must be positive")
    if "P1" in result and "P2" in result and float(result["P2"]) <= float(result["P1"]):
        raise ValueError("P2 must be greater than P1")
    if result.get("input_format", "float32") not in {"float32", "uint8_0_255"}:
        raise ValueError("input_format must be float32 or uint8_0_255")
    return result


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Variant:
    """One physical matcher run: a backend, complete parameters and identity."""
    match_id: str
    name: str
    parameters: dict
    backend: str = "mgm"

    @property
    def directory(self) -> str:
        return f"{self.name}__{self.match_id}"


@dataclass(frozen=True)
class Pair:
    region_id: str
    pair_id: str
    site: str
    left_image: Path
    right_image: Path
    left_rpc: Path
    right_rpc: Path
    left_angle_deg: float | None = None
    right_angle_deg: float | None = None
    convergence_angle_deg: float | None = None
    source_left_image: Path | None = None
    source_right_image: Path | None = None
    source_left_rpc: Path | None = None
    source_right_rpc: Path | None = None
    input_sampling: dict | None = field(default=None, compare=False, repr=False)

    @property
    def key(self) -> str:
        return f"{self.region_id}/{self.pair_id}"


@dataclass(frozen=True)
class Outputs:
    """What survives a run. The UTM DSM and the JSON reports always do."""
    disparity: bool = False           # per variant, ~W*H*4 bytes
    point_cloud: bool = False         # per variant, npz, ~3*8 bytes per point
    epipolar_cache: str | None = None  # default <output>/epipolar
    reuse_epipolar: bool = True


@dataclass(frozen=True)
class InputSampling:
    """Pixel-center-aligned image/RPC sampling before rectification."""
    source_resolution_m: float = 1.0
    target_resolution_m: float = 1.0
    resampling: str = "average"
    scale_disparity_range: bool = True
    match_padding_pixels: int | str = 0

    def __post_init__(self) -> None:
        source = float(self.source_resolution_m)
        target = float(self.target_resolution_m)
        if not source > 0 or not target > 0:
            raise ValueError("input_sampling resolutions must be positive")
        if target < source:
            raise ValueError(
                "input_sampling.target_resolution_m must be >= source_resolution_m")
        if self.resampling != "average":
            raise ValueError("input_sampling.resampling currently supports only average")
        padding = self.match_padding_pixels
        if isinstance(padding, str):
            if padding.lower() != "auto":
                raise ValueError(
                    "input_sampling.match_padding_pixels must be a non-negative integer or 'auto'")
            padding = "auto"
        elif isinstance(padding, bool) or int(padding) != padding or int(padding) < 0:
            raise ValueError(
                "input_sampling.match_padding_pixels must be a non-negative integer or 'auto'")
        else:
            padding = int(padding)
        object.__setattr__(self, "source_resolution_m", source)
        object.__setattr__(self, "target_resolution_m", target)
        object.__setattr__(self, "match_padding_pixels", padding)

    @property
    def scale_factor(self) -> float:
        return self.target_resolution_m / self.source_resolution_m

    @property
    def enabled(self) -> bool:
        return self.scale_factor != 1.0

    def scale_disparity(self, value: int | float) -> int | float:
        scaled = float(value) / self.scale_factor
        return int(scaled) if scaled.is_integer() else scaled


@dataclass(frozen=True)
class Runtime:
    threads: int = 0                    # 0 -> os.cpu_count()
    workers: int = 0                    # 0 -> min(jobs, threads)
    chunk_size: int = 200_000
    resolution_m: float = 1.0

    def budget(self) -> int:
        return self.threads if self.threads > 0 else (os.cpu_count() or 1)

    def split(self, jobs: int) -> tuple[int, int]:
        """Return (workers, mgm_threads) for `jobs` independent match variants."""
        budget = self.budget()
        workers = self.workers if self.workers > 0 else min(max(jobs, 1), budget)
        workers = max(1, min(workers, max(jobs, 1)))
        return workers, max(1, budget // workers)


@dataclass(frozen=True)
class Config:
    path: Path
    root: Path
    pairs: tuple[Pair, ...]
    variants: tuple[Variant, ...]
    runtime: Runtime
    outputs: Outputs
    input_sampling: InputSampling
    match_backend: str
    mgm_executable: Path
    dl_source: Path
    rectifier_source: Path
    rpctri_source: Path
    max_convergence_angle_deg: float
    rejected_pairs: tuple[dict, ...] = field(default_factory=tuple)

    def fingerprint(self) -> str:
        payload = {
            "match_backend": self.match_backend,
            "variants": [variant.parameters for variant in self.variants],
            "pairs": [pair.key for pair in self.pairs],
            "resolution_m": self.runtime.resolution_m,
            "input_sampling": {
                "source_resolution_m": self.input_sampling.source_resolution_m,
                "target_resolution_m": self.input_sampling.target_resolution_m,
                "resampling": self.input_sampling.resampling,
                "scale_disparity_range": self.input_sampling.scale_disparity_range,
                "match_padding_pixels": self.input_sampling.match_padding_pixels,
            },
        }
        return sha256(canonical(payload).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _resolve(root: Path, value: str | Path) -> Path:
    """Relative paths are read against `root`; absolute paths are taken as given."""
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _plan_pairs(document: dict, root: Path) -> tuple[list[Pair], list[dict], float]:
    pairing = document.get("pairing", {})
    max_angle = float(pairing.get("max_convergence_angle_deg", 45.0))
    if not 0 < max_angle <= 180:
        raise ValueError("pairing.max_convergence_angle_deg must be in (0, 180]")
    allowed_pair_ids = pairing.get("allowed_pair_ids")
    if allowed_pair_ids is not None:
        if (not isinstance(allowed_pair_ids, list) or not allowed_pair_ids
                or any(not isinstance(value, str) or not value.strip()
                       for value in allowed_pair_ids)):
            raise ValueError(
                "pairing.allowed_pair_ids must be a non-empty list of strings")
        allowed_pair_ids = [value.strip() for value in allowed_pair_ids]
        if len(set(allowed_pair_ids)) != len(allowed_pair_ids):
            raise ValueError("pairing.allowed_pair_ids must not contain duplicates")
    pairs: list[Pair] = []
    rejected: list[dict] = []
    seen_regions: set[str] = set()
    for region in document.get("regions", []):
        region_id = slug(region["id"])
        if region_id in seen_regions:
            raise ValueError(f"duplicate region id: {region_id}")
        seen_regions.add(region_id)
        site = str(region.get("site", region_id))
        views = []
        for view in region.get("views", []):
            for required in ("id", "angle_deg", "image", "rpc"):
                if required not in view:
                    raise ValueError(f"region {region_id}: a view is missing {required}")
            views.append({**view, "id": slug(view["id"]), "angle_deg": float(view["angle_deg"])})
        if len(views) < 2:
            raise ValueError(f"region {region_id} requires at least two views")
        if len({view["id"] for view in views}) != len(views):
            raise ValueError(f"region {region_id} has duplicate view ids")
        views.sort(key=lambda item: (item["angle_deg"], item["id"]))
        if allowed_pair_ids is not None:
            available = {f"{left['id']}__{right['id']}"
                         for left, right in combinations(views, 2)}
            unknown = sorted(set(allowed_pair_ids) - available)
            if unknown:
                raise ValueError(
                    f"region {region_id} does not contain selected pair IDs: {unknown}")
        for left, right in combinations(views, 2):
            convergence = abs(right["angle_deg"] - left["angle_deg"])
            pair_id = f"{left['id']}__{right['id']}"
            if allowed_pair_ids is not None and pair_id not in allowed_pair_ids:
                rejected.append({
                    "region_id": region_id, "pair_id": pair_id,
                    "convergence_angle_deg": convergence,
                    "reason": "not_selected",
                })
                continue
            if convergence == 0 or convergence > max_angle:
                rejected.append({
                    "region_id": region_id, "pair_id": pair_id,
                    "convergence_angle_deg": convergence,
                    "reason": "zero_baseline" if convergence == 0 else "exceeds_max_convergence_angle",
                })
                continue
            pairs.append(Pair(
                region_id=region_id, pair_id=pair_id, site=site,
                left_image=_resolve(root, left["image"]), right_image=_resolve(root, right["image"]),
                left_rpc=_resolve(root, left["rpc"]), right_rpc=_resolve(root, right["rpc"]),
                left_angle_deg=left["angle_deg"], right_angle_deg=right["angle_deg"],
                convergence_angle_deg=convergence,
            ))
    if not pairs:
        raise ValueError("configuration produced no acceptable pairs")
    return pairs, rejected, max_angle


def _name_token(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "m").replace("+", "p").replace(".", "p")
    return "".join(character if character.isalnum() else "-" for character in text).strip("-") or "value"


def _assign_names(variants: list[dict], *, backend: str = "mgm") -> list[Variant]:
    """Name variants after the parameters that actually differ between them."""
    name_order = NAME_ORDER if backend == "mgm" else DL_NAME_ORDER
    varying = [name for name in name_order
               if len({canonical(item.get(name)) for item in variants}) > 1]
    result = []
    for parameters in variants:
        parts = [f"{NAME_TOKENS.get(name, name.lower())}-{_name_token(parameters[name])}"
                 for name in varying if parameters.get(name) is not None]
        identity = parameters if backend == "mgm" else {
            "backend": backend, "parameters": parameters}
        match_id = "m_" + sha256(canonical(identity).encode()).hexdigest()[:12]
        result.append(Variant(match_id, "__".join(parts) or "default", parameters, backend))
    return result


def _expand_variants(document: dict, *, backend: str = "mgm") -> list[Variant]:
    settings = document.get("match", {})
    defaults = BASE_PARAMETERS if backend == "mgm" else DL_BASE_PARAMETERS
    base = {**defaults, **settings.get("base", {})}
    concrete_tiling = STEREO_TILING_PARAMETERS - {"stereo_tile_profile"}
    legacy_dl_tiling = {"tile_core", "fixed_window"} if backend == "dl" else set()
    if ("stereo_tile_profile" not in base
            and not concrete_tiling.intersection(base)
            and not legacy_dl_tiling.intersection(base)):
        base["stereo_tile_profile"] = "balanced"
    grid = settings.get("grid", {}) or {}
    cases = settings.get("cases") or [{}]
    derived = settings.get("derived", {}) or {}
    for location, mapping in (("base", base), ("grid", grid), ("derived", derived)):
        allowed = PARAMETERS_BY_BACKEND[backend]
        if backend == "mgm" and location == "grid":
            allowed = allowed | MGM_PLANNING_PARAMETERS
        unknown = set(mapping) - allowed
        if unknown:
            raise ValueError(
                f"unknown {backend} matcher parameter(s) in match.{location}: {sorted(unknown)}")
    if grid and settings.get("cases"):
        raise ValueError("match.grid and match.cases are mutually exclusive")

    domains = [value if isinstance(value, list) else [value] for value in grid.values()]
    candidates = ([dict(zip(grid, values)) for values in product(*domains)]
                  if grid else cases)
    seen: dict[str, dict] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("match.cases entries must be mappings")
        parameters = {**base, **candidate}
        for name, expression in derived.items():
            parameters[name] = evaluate_expression(expression, parameters)
        for name in MGM_PLANNING_PARAMETERS:
            parameters.pop(name, None)
        parameters = validate_parameters(parameters, backend=backend)
        seen.setdefault(canonical(parameters), parameters)
    return _assign_names(list(seen.values()), backend=backend)


def _scale_disparity_ranges(variants: list[Variant], sampling: InputSampling,
                            *, backend: str) -> list[Variant]:
    if not sampling.enabled or not sampling.scale_disparity_range:
        return variants
    scaled = []
    for variant in variants:
        parameters = dict(variant.parameters)
        parameters["disparity_min"] = sampling.scale_disparity(parameters["disparity_min"])
        parameters["disparity_max"] = sampling.scale_disparity(parameters["disparity_max"])
        # A named profile has already been resolved to concrete geometry. Re-run
        # validation against the profile itself so scaling remains idempotent.
        profile = parameters.get("stereo_tile_profile")
        if profile is not None:
            concrete = STEREO_TILING_PARAMETERS - {"stereo_tile_profile"}
            validation_parameters = {
                key: value for key, value in parameters.items() if key not in concrete
            }
            validated = validate_parameters(validation_parameters, backend=backend)
            validated.update({key: parameters[key] for key in concrete if key in parameters})
            parameters = validated
        else:
            parameters = validate_parameters(parameters, backend=backend)
        scaled.append(parameters)
    return _assign_names(scaled, backend=backend)


def _load_document(config_path: Path) -> dict:
    document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    inherited = document.pop("extends", None)
    if inherited is None:
        return document
    base_path = _resolve(config_path.parent, inherited)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    if "extends" in base:
        raise ValueError("configuration inheritance is limited to one level")
    base["root"] = str(_resolve(base_path.parent, base.get("root", ".")))
    return {**base, **document}


def load(path: str | Path, *, threads: int | None = None,
         target_resolution_m: float | None = None) -> Config:
    config_path = Path(path).resolve()
    document = _load_document(config_path)
    # `root` is relative to the config file; everything else is relative to root.
    root = _resolve(config_path.parent, document.get("root", "."))
    pairs, rejected, max_angle = _plan_pairs(document, root)
    runtime_settings = dict(document.get("runtime", {}))
    if threads is not None:
        runtime_settings["threads"] = int(threads)
    cores = document.get("cores", {})
    backend = str(document.get("match", {}).get("backend", "mgm")).lower()
    if backend not in MATCH_BACKENDS:
        raise ValueError(f"match.backend must be one of {MATCH_BACKENDS}")
    sampling_settings = dict(document.get("input_sampling", {}))
    if target_resolution_m is not None:
        sampling_settings["target_resolution_m"] = float(target_resolution_m)
    sampling = InputSampling(**sampling_settings)
    variants = _scale_disparity_ranges(
        _expand_variants(document, backend=backend), sampling, backend=backend)
    return Config(
        path=config_path,
        root=root,
        pairs=tuple(pairs),
        variants=tuple(variants),
        runtime=Runtime(**runtime_settings),
        outputs=Outputs(**document.get("outputs", {})),
        input_sampling=sampling,
        match_backend=backend,
        mgm_executable=_resolve(root, cores.get("mgm", "fsp3d/native/mgm_simd/build/mgm")),
        dl_source=_resolve(root, cores.get("dl", "fsp3d/dl_plugins")),
        rectifier_source=_resolve(root, cores.get("rectifier", ".")),
        rpctri_source=_resolve(root, cores.get("rpctri", "fsp3d/native/rpctri_turbo/python")),
        max_convergence_angle_deg=max_angle,
        rejected_pairs=tuple(rejected),
    )
