"""Pluggable dense-matching backends.

Backends consume one rectified, normalized stereo pair and return disparity in
the pipeline convention ``u_right = u_left + disparity`` on the original
rectified grid.  Adding a backend only requires implementing ``MatcherBackend``
and registering one instance; triangulation and rasterization stay unchanged.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

from .stereo_tiling import StereoTilePlan, TileAccumulator, pad_source_window


# Full WorldView strips contain hundreds to thousands of 1024 px inference tiles.
# Keep a bounded timeout, but allow one model process to finish a production strip.
DEFAULT_MATCH_TIMEOUT_SECONDS = 96.0 * 60.0 * 60.0


ENVIRONMENT_PARAMETERS = ("TSGM", "TSGM_ITER", "TSGM_FIX_OVERCOUNT", "MEDIAN",
                          "TESTLRRL", "TESTLRRL_TAU", "NCC_EXACT")


@dataclass(frozen=True)
class Match:
    disparity: np.ndarray          # float32, NaN where rejected
    valid: np.ndarray              # bool
    report: dict


@dataclass(frozen=True)
class MatchRequest:
    left: np.ndarray
    right: np.ndarray
    left_valid: np.ndarray
    right_valid: np.ndarray
    parameters: dict
    workspace: Path
    threads: int
    pin: bool
    executable: Path | None = None
    left_input: Path | None = None
    right_input: Path | None = None
    dl_source: Path | None = None
    timeout: float = DEFAULT_MATCH_TIMEOUT_SECONDS
    match_padding_pixels: int = 0


class MatcherBackend(ABC):
    """Stable extension point for one matching implementation."""

    name: str

    @abstractmethod
    def run(self, request: MatchRequest) -> Match:
        """Return original-grid float32 disparity in the fsp3d convention."""


_BACKENDS: dict[str, MatcherBackend] = {}


def register_backend(backend: MatcherBackend) -> None:
    name = str(backend.name).lower()
    if not name or name in _BACKENDS:
        raise ValueError(f"matching backend is empty or already registered: {name!r}")
    _BACKENDS[name] = backend


def available_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def run_backend(name: str, request: MatchRequest) -> Match:
    try:
        backend = _BACKENDS[str(name).lower()]
    except KeyError as exc:
        raise ValueError(
            f"unknown matching backend {name!r}; available: {available_backends()}") from exc
    return backend.run(request)


def mgm_input_array(values: np.ndarray, valid: np.ndarray, input_format: str) -> np.ndarray:
    """Convert a normalized raster to the array MGM reads; invalid pixels are zero."""
    if values.shape != valid.shape:
        raise ValueError("normalized raster and validity mask shapes differ")
    if np.any(valid & ~np.isfinite(values)):
        raise ValueError("valid normalized pixels must be finite")
    if input_format == "uint8_0_255":
        output = np.zeros(values.shape, dtype=np.uint8)
        selected = np.asarray(values[valid], dtype=np.float32)
        np.clip(selected, 0, 255, out=selected)
        np.rint(selected, out=selected)
        output[valid] = selected.astype(np.uint8)
        return output
    if input_format == "float32":
        output = np.zeros(values.shape, dtype=np.float32)
        np.copyto(output, values, where=valid, casting="unsafe")
        return output
    raise ValueError(f"unsupported MGM input format: {input_format}")


def mgm_invocation(executable: Path, parameters: dict, left: Path, right: Path,
                   disparity: Path, cost: Path, *, threads: int, pin: bool
                   ) -> tuple[list[str], dict[str, str]]:
    environment = {name: str(parameters[name]) for name in ENVIRONMENT_PARAMETERS
                   if parameters.get(name) is not None}
    if parameters.get("window") is not None:
        environment["CENSUS_NCC_WIN"] = str(parameters["window"])
    environment["OMP_NUM_THREADS"] = str(int(threads))
    environment["OMP_DYNAMIC"] = "FALSE"
    if pin:
        environment |= {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
    command = [str(executable), "-r", str(parameters["disparity_min"]),
               "-R", str(parameters["disparity_max"]), "-P1", str(parameters["P1"]),
               "-P2", str(parameters["P2"]), "-t", str(parameters["measure"])]
    for flag, parameter_name in (("-O", "directions"), ("-s", "subpixel"),
                                 ("-p", "prefilter"), ("-truncDist", "truncDist")):
        if parameter_name in parameters:
            command += [flag, str(parameters[parameter_name])]
    command += [str(left), str(right), str(disparity), str(cost)]
    if os.name == "nt" and executable.is_file() and executable.read_bytes()[:4] == b"\x7fELF":
        def _to_wsl(p: Path) -> str:
            rp = p.resolve()
            drv = rp.drive.rstrip(":").lower()
            return f"/mnt/{drv}/{rp.as_posix().split(':', 1)[1].lstrip('/')}"

        wsl_cmd = [
            "wsl.exe", "env", *(f"{k}={v}" for k, v in environment.items()),
            _to_wsl(executable), "-r", str(parameters["disparity_min"]),
            "-R", str(parameters["disparity_max"]), "-P1", str(parameters["P1"]),
            "-P2", str(parameters["P2"]), "-t", str(parameters["measure"]),
        ]
        for flag, parameter_name in (("-O", "directions"), ("-s", "subpixel"),
                                     ("-p", "prefilter"), ("-truncDist", "truncDist")):
            if parameter_name in parameters:
                wsl_cmd += [flag, str(parameters[parameter_name])]
        wsl_cmd += [_to_wsl(left), _to_wsl(right), _to_wsl(disparity), _to_wsl(cost)]
        return wsl_cmd, environment
    return command, environment


def _filter_disparity(disparity: np.ndarray, left_valid: np.ndarray,
                      right_valid: np.ndarray, low: float, high: float
                      ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Apply the backend-independent original-grid acceptance mask."""
    disparity = np.asarray(disparity, dtype=np.float32)
    if disparity.shape != left_valid.shape or disparity.shape != right_valid.shape:
        raise RuntimeError(
            f"matcher output/mask shapes differ: {disparity.shape}, "
            f"{left_valid.shape}, {right_valid.shape}")
    finite = np.isfinite(disparity)
    right_columns = np.arange(disparity.shape[1], dtype=np.float32)[None, :] + disparity
    sampled = np.zeros(disparity.shape, dtype=np.int32)
    sampled[finite] = np.rint(right_columns[finite]).astype(np.int32)
    in_bounds = finite & (sampled >= 0) & (sampled < disparity.shape[1])
    right_ok = np.zeros(disparity.shape, dtype=bool)
    rows, columns = np.nonzero(in_bounds)
    right_ok[rows, columns] = right_valid[rows, sampled[rows, columns]]
    valid = in_bounds & left_valid & right_ok & (disparity >= low) & (disparity <= high)
    disparity = disparity.copy()
    disparity[~valid] = np.nan
    count = int(valid.sum())
    if not count:
        raise RuntimeError("matcher produced zero accepted coverage")
    accepted = disparity[valid]
    quantiles = np.quantile(accepted, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
    return disparity, valid, {
        "valid_count": count,
        "valid_percentage": 100.0 * count / valid.size,
        "disparity_quantiles": dict(zip(
            ("q00", "q01", "q25", "q50", "q75", "q99", "q100"),
            map(float, quantiles))),
    }


class MgmBackend(MatcherBackend):
    name = "mgm"

    @staticmethod
    def _write_tile(path: Path, array: np.ndarray) -> None:
        profile = {
            "driver": "GTiff", "height": array.shape[0], "width": array.shape[1],
            "count": 1, "dtype": array.dtype,
        }
        with rasterio.open(path, "w", **profile) as target:
            target.write(array, 1)

    def _run_tiled(self, request: MatchRequest) -> Match:
        parameters = request.parameters
        shape = tuple(map(int, np.asarray(request.left_valid).shape))
        plan = StereoTilePlan.build(
            shape, window=parameters["stereo_tile_window"],
            core=parameters["stereo_tile_core"],
            stride=parameters["stereo_tile_stride"],
            reserve=parameters["stereo_tile_reserve"],
            feather_pixels=parameters["stereo_tile_feather_pixels"],
            disparity_min=parameters["disparity_min"],
            disparity_max=parameters["disparity_max"],
            padding=parameters["stereo_tile_padding"],
            merge=parameters["stereo_tile_merge"])
        accumulator = TileAccumulator(plan)
        padding = int(request.match_padding_pixels)
        left_tile = request.workspace / "left_tile.tif"
        right_tile = request.workspace / "right_tile.tif"
        disparity_path = request.workspace / "disparity_tile.tif"
        cost_path = request.workspace / "cost_tile.tif"
        timings = {"write": 0.0, "inference": 0.0, "read_merge": 0.0}
        first_command: list[str] | None = None
        environment: dict[str, str] | None = None
        stdout_tail = stderr_tail = ""
        temporaries = (left_tile, right_tile, disparity_path, cost_path)
        try:
            with rasterio.open(request.left_input) as left_source, \
                    rasterio.open(request.right_input) as right_source:
                expected = (shape[0] + 2 * padding, shape[1] + 2 * padding)
                if (left_source.shape != expected or right_source.shape != expected):
                    raise RuntimeError(
                        f"MGM tiled inputs have shapes {left_source.shape}/{right_source.shape}; "
                        f"expected {expected}")
                for tile in plan.tiles:
                    source_window = Window(
                        tile.source_x0 + padding, tile.source_y0 + padding,
                        tile.source_x1 - tile.source_x0,
                        tile.source_y1 - tile.source_y0)
                    started = perf_counter()
                    left = pad_source_window(
                        left_source.read(1, window=source_window), tile, plan.padding)
                    right = pad_source_window(
                        right_source.read(1, window=source_window), tile, plan.padding)
                    self._write_tile(left_tile, left)
                    self._write_tile(right_tile, right)
                    timings["write"] += perf_counter() - started
                    command, tile_environment = mgm_invocation(
                        request.executable, parameters, left_tile, right_tile,
                        disparity_path, cost_path, threads=request.threads, pin=request.pin)
                    if first_command is None:
                        first_command, environment = command, tile_environment
                    started = perf_counter()
                    completed = subprocess.run(
                        command, capture_output=True, text=True, timeout=request.timeout,
                        env=os.environ | tile_environment)
                    timings["inference"] += perf_counter() - started
                    stdout_tail, stderr_tail = completed.stdout[-2000:], completed.stderr[-2000:]
                    if completed.returncode:
                        raise RuntimeError(
                            f"MGM tile {tile.index} failed ({completed.returncode}): "
                            f"{completed.stderr[-2000:]}")
                    started = perf_counter()
                    with rasterio.open(disparity_path) as dataset:
                        raw = dataset.read(1)
                    disparity_path.unlink(missing_ok=True)
                    cost_path.unlink(missing_ok=True)
                    tile_valid = (np.isfinite(raw)
                                  & (raw >= float(parameters["disparity_min"]))
                                  & (raw <= float(parameters["disparity_max"])))
                    accumulator.add(tile, raw, tile_valid)
                    timings["read_merge"] += perf_counter() - started
        finally:
            for temporary in temporaries:
                temporary.unlink(missing_ok=True)
        merged, spread, contributors = accumulator.finish()
        started = perf_counter()
        disparity, valid, statistics = _filter_disparity(
            merged, request.left_valid, request.right_valid,
            parameters["disparity_min"], parameters["disparity_max"])
        timings["filter"] = perf_counter() - started
        timings["total"] = sum(timings.values())
        return Match(disparity, valid, {
            "backend": self.name,
            "method": parameters["measure"],
            "command_template": first_command,
            "environment": environment or {},
            "stereo_tiling": plan.report(
                contributors=contributors, spread=spread, spread_valid=valid),
            "match_padding": {
                "pixels_each_side": padding,
                "role": "materialized input transport only; excluded before tile planning",
                "padding_valid": False,
            },
            **statistics,
            "disparity_convention": "u_right = u_left + disparity",
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            "timings_seconds": timings,
        })

    def run(self, request: MatchRequest) -> Match:
        if request.executable is None or request.left_input is None or request.right_input is None:
            raise ValueError("MGM requires an executable and two materialized input rasters")
        if request.parameters.get("stereo_tile_window", 0):
            return self._run_tiled(request)
        timings: dict[str, float] = {}
        disparity_path = request.workspace / "disparity.tif"
        cost_path = request.workspace / "cost.tif"
        command, environment = mgm_invocation(
            request.executable, request.parameters, request.left_input, request.right_input,
            disparity_path, cost_path, threads=request.threads, pin=request.pin)
        started = perf_counter()
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=request.timeout,
            env=os.environ | environment)
        timings["inference"] = perf_counter() - started
        if completed.returncode:
            raise RuntimeError(
                f"MGM failed ({completed.returncode}): {completed.stderr[-2000:]}")
        started = perf_counter()
        try:
            with rasterio.open(disparity_path) as dataset:
                raw = dataset.read(1)
        finally:
            disparity_path.unlink(missing_ok=True)
            cost_path.unlink(missing_ok=True)
        timings["read"] = perf_counter() - started
        started = perf_counter()
        padding = int(request.match_padding_pixels)
        expected_shape = tuple(np.asarray(request.left_valid).shape)
        if padding:
            padded_shape = (expected_shape[0] + 2 * padding,
                            expected_shape[1] + 2 * padding)
            if raw.shape != padded_shape:
                raise RuntimeError(
                    f"padded matcher output has shape {raw.shape}; expected {padded_shape}")
            raw = raw[padding:-padding, padding:-padding]
        elif raw.shape != expected_shape:
            raise RuntimeError(
                f"matcher output has shape {raw.shape}; expected {expected_shape}")
        disparity, valid, statistics = _filter_disparity(
            raw, request.left_valid, request.right_valid,
            request.parameters["disparity_min"], request.parameters["disparity_max"])
        timings["filter"] = perf_counter() - started
        timings["total"] = sum(timings.values())
        return Match(disparity, valid, {
            "backend": self.name,
            "method": request.parameters["measure"],
            "command": command,
            "environment": environment,
            "match_padding": {
                "pixels_each_side": padding,
                "input_shape": list(padded_shape if padding else expected_shape),
                "output_shape_after_crop": list(expected_shape),
                "fill_value": 0,
                "padding_valid": False,
            },
            **statistics,
            "disparity_convention": "u_right = u_left + disparity",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "timings_seconds": timings,
        })


def _resize_plan(shape: tuple[int, int], input_size: int | None, resize_mode: str
                 ) -> tuple[tuple[int, int], float, float]:
    height, width = map(int, shape)
    if resize_mode == "none":
        return (height, width), 1.0, 1.0
    if resize_mode != "longest_side":
        raise ValueError(f"unsupported DL resize mode: {resize_mode}")
    scale = float(input_size) / float(max(height, width))
    resized_height = max(1, int(round(height * scale)))
    resized_width = max(1, int(round(width * scale)))
    return ((resized_height, resized_width),
            resized_width / float(width), resized_height / float(height))


def _prepare_dl_image(values: np.ndarray, valid: np.ndarray,
                      target_shape: tuple[int, int]) -> tuple[np.ndarray, float, str]:
    if values.shape != valid.shape:
        raise ValueError("DL image and validity mask shapes differ")
    finite_valid = valid & np.isfinite(values)
    if not finite_valid.any():
        raise ValueError("DL input contains no finite valid pixels")
    fill = float(np.median(values[finite_valid]))
    image = np.where(finite_valid, values, fill).astype(np.float32, copy=False)
    if image.shape == target_shape:
        return image, fill, "none"
    interpolation = cv2.INTER_AREA if target_shape[0] < image.shape[0] \
        or target_shape[1] < image.shape[1] else cv2.INTER_LINEAR
    resized = cv2.resize(
        image, (target_shape[1], target_shape[0]), interpolation=interpolation)
    return resized.astype(np.float32, copy=False), fill, (
        "area" if interpolation == cv2.INTER_AREA else "linear")


_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[str, str, str], Any] = {}
_DLL_DIRECTORY_HANDLES: list[Any] = []
_DLL_DIRECTORIES: set[str] = set()
_DLL_LIBRARY_HANDLES: list[Any] = []
_DLL_LIBRARIES: set[str] = set()
_ORT_117_CUDA11_DLL_ORDER = (
    "cudart64_110.dll", "cublasLt64_11.dll", "cublas64_11.dll",
    "cufft64_10.dll", "cudnn_ops_infer64_8.dll",
    "cudnn_ops_train64_8.dll", "cudnn_cnn_infer64_8.dll",
    "cudnn_cnn_train64_8.dll", "cudnn_adv_infer64_8.dll",
    "cudnn_adv_train64_8.dll", "cudnn64_8.dll",
)


def configure_cuda_dll_search() -> tuple[str, ...]:
    """Register explicit Windows CUDA/cuDNN DLL directories for ONNX Runtime.

    Python 3.8+ no longer uses PATH alone for extension dependency resolution.
    Operators may point ``FSP3D_CUDA_DLL_DIRS`` at one or more existing DLL
    directories (separated by ``os.pathsep``). Handles remain alive for the
    process lifetime. Linux relies on its normal loader configuration.
    """
    if os.name != "nt":
        return ()
    configured = os.environ.get("FSP3D_CUDA_DLL_DIRS", "").strip()
    if not configured:
        return tuple(sorted(_DLL_DIRECTORIES))
    with _SESSION_LOCK:
        for value in configured.split(os.pathsep):
            if not value.strip():
                continue
            directory = str(Path(value.strip()).expanduser().resolve())
            if directory in _DLL_DIRECTORIES:
                continue
            if not Path(directory).is_dir():
                raise FileNotFoundError(
                    f"FSP3D_CUDA_DLL_DIRS entry is not a directory: {directory}")
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory))
            _DLL_DIRECTORIES.add(directory)
            # The project pins ONNX Runtime 1.17.0. Its Windows wheel links to
            # CUDA 11 and cuDNN 8 by filename. Explicit preloading is necessary
            # because the provider itself uses LoadLibrary and does not inherit
            # Python's add_dll_directory search in every ORT build.
            import ctypes
            for name in _ORT_117_CUDA11_DLL_ORDER:
                library = Path(directory) / name
                identity = str(library).lower()
                if library.is_file() and identity not in _DLL_LIBRARIES:
                    _DLL_LIBRARY_HANDLES.append(ctypes.WinDLL(str(library)))
                    _DLL_LIBRARIES.add(identity)
    return tuple(sorted(_DLL_DIRECTORIES))


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_dense_matching(source: Path):
    source = Path(source).resolve()
    if not (source / "dense_matching" / "matcher.py").is_file():
        raise FileNotFoundError(f"DL dense-matching source is missing under {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = importlib.import_module("dense_matching")
    module_path = Path(module.__file__).resolve()
    if source not in module_path.parents:
        raise RuntimeError(
            f"dense_matching resolved outside the configured reference source: {module_path}")
    return module


def _session(source: Path, model: str, device: str):
    key = (str(Path(source).resolve()), model, device)
    configure_cuda_dll_search()
    with _SESSION_LOCK:
        if key not in _SESSION_CACHE:
            module = _load_dense_matching(Path(source))
            _SESSION_CACHE[key] = module.DenseMatcher(model, device=device)
        return _SESSION_CACHE[key]


class DeepLearningBackend(MatcherBackend):
    name = "dl"

    @staticmethod
    def _plugin_directory(source: Path, model: str) -> Path | None:
        candidate = Path(source).resolve() / model
        return candidate if (candidate / "plugin.json").is_file() else None

    def _run_plugin(self, request: MatchRequest, plugin: Path) -> Match:
        from .plugin_runtime import PluginSpec

        parameters = request.parameters
        if parameters["device"] not in {"auto", "cuda"}:
            raise ValueError("PyTorch model plugins require device=cuda or auto")
        if parameters["resize_mode"] != "none":
            raise ValueError("PyTorch model plugins require resize_mode=none; use tiling")
        spec = PluginSpec.load(plugin)
        actual_sha = spec.validate()
        if parameters.get("plugin_version") not in (None, spec.version):
            raise ValueError(
                f"configured plugin_version does not match {spec.name}: "
                f"{parameters['plugin_version']} != {spec.version}")
        if parameters.get("checkpoint_sha256") not in (None, actual_sha):
            raise ValueError(f"configured checkpoint_sha256 does not match {spec.name}")

        input_path = request.workspace / "plugin_input.npz"
        output_path = request.workspace / "plugin_disparity.npy"
        report_path = request.workspace / "plugin_report.json"
        np.savez(
            input_path,
            left=np.asarray(request.left, dtype=np.float32),
            right=np.asarray(request.right, dtype=np.float32),
            left_valid=np.asarray(request.left_valid, dtype=np.uint8),
            right_valid=np.asarray(request.right_valid, dtype=np.uint8),
        )
        command = [
            sys.executable, "-m", "fsp3d.plugin_worker",
            "--plugin", str(plugin), "--input", str(input_path),
            "--output", str(output_path), "--report", str(report_path),
            "--tile-core", str(parameters["tile_core"]),
            "--tile-context", str(parameters["tile_context"]),
        ]
        if parameters.get("stereo_tile_window", 0):
            command.extend([
                "--stereo-tile-window", str(parameters["stereo_tile_window"]),
                "--stereo-tile-core", str(parameters["stereo_tile_core"]),
                "--stereo-tile-stride", str(parameters["stereo_tile_stride"]),
                "--stereo-tile-reserve", str(parameters["stereo_tile_reserve"]),
                "--stereo-tile-feather-pixels",
                str(parameters["stereo_tile_feather_pixels"]),
                "--stereo-tile-padding", str(parameters["stereo_tile_padding"]),
                "--stereo-tile-merge", str(parameters["stereo_tile_merge"]),
                "--disparity-min", str(parameters["disparity_min"]),
                "--disparity-max", str(parameters["disparity_max"]),
            ])
            if "fixed_inference_scale" in parameters:
                command.extend([
                    "--fixed-inference-scale",
                    str(parameters["fixed_inference_scale"]),
                ])
        if parameters.get("fixed_window", 0):
            command.extend([
                "--fixed-window", str(parameters["fixed_window"]),
                "--fixed-stride", str(parameters["fixed_stride"]),
                "--fixed-guard", str(parameters["fixed_guard"]),
                "--fixed-padding", str(parameters["fixed_padding"]),
                "--fixed-merge", str(parameters["fixed_merge"]),
            ])
            if "fixed_inference_scale" in parameters:
                command.extend([
                    "--fixed-inference-scale",
                    str(parameters["fixed_inference_scale"]),
                ])
        environment = os.environ | {"XFORMERS_DISABLED": "1"}
        started = perf_counter()
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=request.timeout,
            env=environment)
        subprocess_seconds = perf_counter() - started
        if completed.returncode:
            raise RuntimeError(
                f"DL plugin {parameters['model']} failed ({completed.returncode}): "
                f"{completed.stderr[-4000:]}")
        if not output_path.is_file() or not report_path.is_file():
            raise RuntimeError(f"DL plugin {parameters['model']} did not write its outputs")
        model_disparity = np.load(output_path, allow_pickle=False)
        plugin_report = json.loads(report_path.read_text(encoding="utf-8"))

        started = perf_counter()
        # Every packaged adapter declares x_left-x_right. FSP-3D's shared
        # triangulation contract is u_right-u_left, hence the single negation.
        canonical = -np.asarray(model_disparity, dtype=np.float32)
        disparity, valid, statistics = _filter_disparity(
            canonical, request.left_valid, request.right_valid,
            parameters["disparity_min"], parameters["disparity_max"])
        filter_seconds = perf_counter() - started
        timings = {
            "subprocess": subprocess_seconds,
            "inference": float(plugin_report["timings_seconds"]["inference"]),
            "filter": filter_seconds,
            "total": subprocess_seconds + filter_seconds,
        }
        return Match(disparity, valid, {
            "backend": self.name,
            "runtime_kind": "isolated_pytorch_plugin",
            "method": parameters["model"],
            "requested_device": parameters["device"],
            "resolved_device": "cuda",
            "command": command,
            "plugin": plugin_report,
            "model_path": plugin_report["checkpoint"],
            "model_sha256": plugin_report["checkpoint_sha256"],
            **statistics,
            "preprocess": {
                "source_shape": list(map(int, request.left.shape)),
                "resized_shape": list(map(int, request.left.shape)),
                "resize_mode": "none",
                "tile_core": parameters["tile_core"],
                "tile_context": parameters["tile_context"]
                if parameters["tile_core"] else 0,
                "fixed_window": plugin_report.get("fixed_window"),
                "stereo_tiling": plugin_report.get("stereo_tiling"),
                "adapter_owned": True,
            },
            "postprocess": {
                "model_convention": "u_left - u_right",
                "output_convention": "u_right = u_left + disparity",
                "sign_multiplier": -1.0,
                "integer_rounding": False,
            },
            "disparity_convention": "u_right = u_left + disparity",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "timings_seconds": timings,
        })

    def run(self, request: MatchRequest) -> Match:
        if request.dl_source is None:
            raise ValueError("DL matching requires the configured reference source")
        parameters = request.parameters
        plugin = self._plugin_directory(request.dl_source, parameters["model"])
        if plugin is not None:
            return self._run_plugin(request, plugin)
        target_shape, scale_x, scale_y = _resize_plan(
            request.left.shape, parameters["input_size"], parameters["resize_mode"])
        left, left_fill, interpolation = _prepare_dl_image(
            request.left, request.left_valid, target_shape)
        right, right_fill, right_interpolation = _prepare_dl_image(
            request.right, request.right_valid, target_shape)
        if interpolation != right_interpolation:
            raise RuntimeError("left/right DL resize interpolation differs")

        matcher = _session(request.dl_source, parameters["model"], parameters["device"])
        started = perf_counter()
        model_disparity = np.asarray(matcher.predict(left, right), dtype=np.float32)
        inference_seconds = perf_counter() - started
        if model_disparity.shape != target_shape:
            raise RuntimeError(
                f"DL model returned {model_disparity.shape}, expected {target_shape}")

        started = perf_counter()
        # The bundled models emit u_left-u_right at the resized resolution.
        # Convert the sign first, interpolate only float32 values, then convert
        # horizontal pixel units using the exact realized width ratio.
        canonical_scaled = -model_disparity
        if target_shape != request.left.shape:
            restored = cv2.resize(
                canonical_scaled, (request.left.shape[1], request.left.shape[0]),
                interpolation=cv2.INTER_LINEAR)
        else:
            restored = canonical_scaled
        restored = np.asarray(restored, dtype=np.float32) / np.float32(scale_x)
        restore_seconds = perf_counter() - started

        started = perf_counter()
        disparity, valid, statistics = _filter_disparity(
            restored, request.left_valid, request.right_valid,
            parameters["disparity_min"], parameters["disparity_max"])
        filter_seconds = perf_counter() - started
        providers = list(matcher.session.get_providers())
        model_path = Path(matcher.model_path).resolve()
        timings = {
            "inference": inference_seconds,
            "restore": restore_seconds,
            "filter": filter_seconds,
            "total": inference_seconds + restore_seconds + filter_seconds,
        }
        return Match(disparity, valid, {
            "backend": self.name,
            "method": parameters["model"],
            "requested_device": parameters["device"],
            "resolved_device": matcher.device,
            "execution_providers": providers,
            "cuda_dll_directories": list(configure_cuda_dll_search()),
            "cuda_preloaded_libraries": sorted(
                str(Path(value).name) for value in _DLL_LIBRARIES),
            "model_path": str(model_path),
            "model_size_bytes": model_path.stat().st_size,
            "model_sha256": _file_sha256(model_path),
            **statistics,
            "preprocess": {
                "source_shape": list(map(int, request.left.shape)),
                "resized_shape": list(map(int, target_shape)),
                "requested_input_size": parameters["input_size"],
                "resize_mode": parameters["resize_mode"],
                "scale_x": scale_x,
                "scale_y": scale_y,
                "interpolation": interpolation,
                "invalid_fill": {"left_median": left_fill, "right_median": right_fill},
                "model_internal_padding": "bottom/right to >=128 and multiple of 64",
            },
            "postprocess": {
                "model_convention": "u_left - u_right",
                "output_convention": "u_right = u_left + disparity",
                "sign_multiplier": -1.0,
                "restore_interpolation": "linear_float32",
                "horizontal_disparity_divisor": scale_x,
                "integer_rounding": False,
            },
            "disparity_convention": "u_right = u_left + disparity",
            "timings_seconds": timings,
        })


register_backend(MgmBackend())
register_backend(DeepLearningBackend())
