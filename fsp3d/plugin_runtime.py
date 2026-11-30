"""Runtime contract for independently packaged PyTorch stereo plugins.

The model bundle deliberately keeps each architecture behind a tiny adapter.
FSP-3D invokes one adapter per subprocess so incompatible vendored modules,
CUDA allocations, and Python dependencies never leak into the next model.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .stereo_tiling import StereoTilePlan, TileAccumulator


class _EdgeEffectAccumulator:
    """Bounded-memory distribution statistics by distance from a model edge."""

    def __init__(self, maximum_distance: int, band_width: int) -> None:
        self.band_width = int(band_width)
        self.band_count = (int(maximum_distance) + self.band_width) // self.band_width
        self.histogram_step = 0.01
        self.histogram_maximum = 512.0
        self.histogram_bins = int(self.histogram_maximum / self.histogram_step)
        self.histogram = np.zeros(
            (self.band_count, self.histogram_bins), dtype=np.uint64)
        self.count = np.zeros(self.band_count, dtype=np.uint64)
        self.total = np.zeros(self.band_count, dtype=np.float64)
        self.maximum = np.zeros(self.band_count, dtype=np.float64)
        self.exceed = {
            threshold: np.zeros(self.band_count, dtype=np.uint64)
            for threshold in (0.5, 1.0, 2.0, 5.0)
        }
        self.pair_count = 0

    def update(self, values: np.ndarray, distance: np.ndarray, axis: int,
               valid: np.ndarray) -> None:
        difference = np.abs(np.asarray(values, dtype=np.float32))
        distance_band = np.asarray(distance, dtype=np.int64) // self.band_width
        self.pair_count += 1
        for band in np.unique(distance_band):
            selection = distance_band == band
            candidate = difference[:, selection] if axis == 1 else difference[selection, :]
            candidate_valid = valid[:, selection] if axis == 1 else valid[selection, :]
            samples = candidate[candidate_valid & np.isfinite(candidate)]
            if not samples.size:
                continue
            samples = samples.astype(np.float64, copy=False)
            self.count[band] += samples.size
            self.total[band] += samples.sum(dtype=np.float64)
            self.maximum[band] = max(self.maximum[band], float(samples.max()))
            for threshold, counts in self.exceed.items():
                counts[band] += np.count_nonzero(samples > threshold)
            finite_histogram = samples[samples < self.histogram_maximum]
            indices = np.floor(
                finite_histogram / self.histogram_step).astype(np.int64)
            self.histogram[band] += np.bincount(
                indices, minlength=self.histogram_bins).astype(np.uint64)

    def combine(self, other: "_EdgeEffectAccumulator") -> "_EdgeEffectAccumulator":
        if self.band_width != other.band_width or self.band_count != other.band_count:
            raise ValueError("edge-effect accumulators use different bins")
        result = _EdgeEffectAccumulator(
            self.band_count * self.band_width - 1, self.band_width)
        result.histogram = self.histogram + other.histogram
        result.count = self.count + other.count
        result.total = self.total + other.total
        result.maximum = np.maximum(self.maximum, other.maximum)
        result.exceed = {
            threshold: self.exceed[threshold] + other.exceed[threshold]
            for threshold in self.exceed
        }
        result.pair_count = self.pair_count + other.pair_count
        return result

    def _quantile(self, band: int, quantile: float) -> float | None:
        count = int(self.count[band])
        if not count:
            return None
        rank = max(0, int(np.ceil(quantile * count)) - 1)
        cumulative = np.cumsum(self.histogram[band], dtype=np.uint64)
        if not cumulative.size or rank >= int(cumulative[-1]):
            return None
        index = int(np.searchsorted(cumulative, rank + 1, side="left"))
        return float((index + 0.5) * self.histogram_step)

    def report(self) -> dict[str, Any]:
        bands = []
        for band in range(self.band_count):
            count = int(self.count[band])
            bands.append({
                "distance_min_px": band * self.band_width,
                "distance_max_px": (band + 1) * self.band_width - 1,
                "count": count,
                "mean_abs_difference_px": (
                    float(self.total[band] / count) if count else None),
                "median_abs_difference_px": self._quantile(band, 0.5),
                "q90_abs_difference_px": self._quantile(band, 0.9),
                "q95_abs_difference_px": self._quantile(band, 0.95),
                "maximum_abs_difference_px": (
                    float(self.maximum[band]) if count else None),
                **{
                    f"fraction_abs_difference_gt_{str(threshold).replace('.', 'p')}px":
                    float(self.exceed[threshold][band] / count) if count else None
                    for threshold in self.exceed
                },
            })

        def stable_width(threshold: float, allowed_fraction: float) -> int | None:
            fractions = [
                (float(self.exceed[threshold][index] / self.count[index])
                 if self.count[index] else np.inf)
                for index in range(self.band_count)
            ]
            for index in range(self.band_count):
                if all(value <= allowed_fraction for value in fractions[index:]):
                    return index * self.band_width
            return None

        return {
            "definition": (
                "Absolute disparity difference between adjacent full 1024-window "
                "predictions, binned by distance to the nearer facing model edge"
            ),
            "band_width_px": self.band_width,
            "histogram_quantile_resolution_px": self.histogram_step,
            "histogram_maximum_px": self.histogram_maximum,
            "adjacent_pair_count": self.pair_count,
            "q95_le_0p5_stable_from_px": stable_width(0.5, 0.05),
            "median_le_0p5_stable_from_px": stable_width(0.5, 0.5),
            "bands": bands,
        }


def _axis_starts(length: int, stride: int) -> list[int]:
    """Return a phase-stable grid; the final short block is padded, not stretched."""
    if length <= 0 or stride <= 0:
        raise ValueError("axis length and stride must be positive")
    return list(range(0, length, stride))


def _smoothstep(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def _axis_weight(
    source_length: int,
    start: int,
    count: int,
    window: int,
    stride: int,
    guard: int,
) -> np.ndarray:
    """Blend only predictions outside their unreliable model-edge guard."""
    weight = np.ones(count, dtype=np.float32)
    overlap = window - stride
    transition = overlap - 2 * guard
    coordinates = np.arange(count, dtype=np.float32)
    if start > 0:
        weight *= _smoothstep((coordinates - guard) / transition)
    if start + count < source_length:
        distance = window - 1 - coordinates
        weight *= _smoothstep((distance - guard) / transition)
    return weight


def _pad_prepared(prepared, pad_bottom: int, pad_right: int, mode: str):
    if pad_bottom == 0 and pad_right == 0:
        return prepared
    if mode not in {"reflect", "replicate", "constant"}:
        raise ValueError(f"unsupported fixed-window padding mode: {mode}")
    result = []
    for item in prepared:
        if isinstance(item, np.ndarray):
            numpy_mode = "edge" if mode == "replicate" else mode
            kwargs = {"constant_values": 0} if numpy_mode == "constant" else {}
            result.append(np.pad(
                item, ((0, 0),) * (item.ndim - 2) + ((0, pad_bottom), (0, pad_right)),
                mode=numpy_mode, **kwargs))
            continue
        import torch.nn.functional as functional
        torch_mode = mode
        if mode == "reflect" and (
            pad_bottom >= item.shape[-2] or pad_right >= item.shape[-1]
        ):
            torch_mode = "replicate"
        result.append(functional.pad(
            item, (0, pad_right, 0, pad_bottom), mode=torch_mode,
            value=0.0 if torch_mode == "constant" else None))
    return tuple(result)


def _stereo_tile_prepared(adapter, prepared, tile, mode: str):
    """Crop real support and pad all four temporary context sides."""
    region = adapter.crop_prepared(
        prepared, tile.source_y0, tile.source_y1,
        tile.source_x0, tile.source_x1)
    result = []
    for item in region:
        padding = (tile.pad_left, tile.pad_right, tile.pad_top, tile.pad_bottom)
        if isinstance(item, np.ndarray):
            numpy_mode = "edge" if mode == "replicate" else mode
            if numpy_mode == "reflect" and (
                    item.shape[-2] <= 1 or item.shape[-1] <= 1):
                numpy_mode = "edge"
            pairs = ((0, 0),) * (item.ndim - 2) + (
                (tile.pad_top, tile.pad_bottom),
                (tile.pad_left, tile.pad_right))
            kwargs = {"constant_values": 0} if numpy_mode == "constant" else {}
            result.append(np.pad(item, pairs, mode=numpy_mode, **kwargs))
            continue
        import torch.nn.functional as functional
        torch_mode = mode
        if mode == "reflect" and (
                tile.pad_top >= item.shape[-2] or tile.pad_bottom >= item.shape[-2]
                or tile.pad_left >= item.shape[-1] or tile.pad_right >= item.shape[-1]):
            torch_mode = "replicate"
        kwargs = {"value": 0.0} if torch_mode == "constant" else {}
        result.append(functional.pad(item, padding, mode=torch_mode, **kwargs))
    return tuple(result)


def _resize_prepared(prepared, target: int):
    import torch
    import torch.nn.functional as functional

    result = []
    for item in prepared:
        tensor = item if isinstance(item, torch.Tensor) else torch.from_numpy(item)
        result.append(functional.interpolate(
            tensor.float(), size=(target, target), mode="bilinear",
            align_corners=False))
    return tuple(result)


def _restore_prediction(prediction: np.ndarray, window: int, scale_x: float) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    tensor = torch.from_numpy(np.ascontiguousarray(prediction))[None, None].float()
    restored = functional.interpolate(
        tensor, size=(window, window), mode="bilinear", align_corners=False)
    return restored[0, 0].numpy() / np.float32(scale_x)


def fixed_window_predict(
    adapter,
    prepared,
    height: int,
    width: int,
    *,
    window: int = 1024,
    stride: int = 512,
    guard: int = 128,
    padding: str = "reflect",
    merge: str = "feather",
    inference_scale: float = 1.0,
    edge_diagnostic_band: int = 0,
    diagnostic_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Fuse exact-size overlapping predictions on one rectified coordinate grid.

    No image is resized.  Short bottom/right blocks are padded only in temporary
    model inputs, cropped back to real source support, and never counted as output.
    A smooth overlap blend suppresses model-window boundaries while ``spread``
    preserves the cross-window disagreement needed for acceptance testing.
    """
    for name, value in (("height", height), ("width", width), ("window", window),
                        ("stride", stride)):
        if int(value) != value or int(value) <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if int(guard) != guard or guard < 0:
        raise ValueError("guard must be a non-negative integer")
    height, width = int(height), int(width)
    window, stride, guard = int(window), int(stride), int(guard)
    if stride >= window:
        raise ValueError("fixed-window stride must be smaller than window")
    if window - stride <= 2 * guard:
        raise ValueError("fixed-window overlap must be greater than twice the guard")
    if merge not in {"hard", "feather"}:
        raise ValueError("fixed-window merge must be hard or feather")
    if not np.isfinite(inference_scale) or not 0 < inference_scale <= 1:
        raise ValueError("fixed-window inference scale must be in (0, 1]")
    inference_target = int(round(window * float(inference_scale)))
    if inference_target < 128 or inference_target % 64:
        raise ValueError(
            "scaled fixed-window side must be at least 128 and divisible by 64")
    realized_scale = inference_target / window
    if int(edge_diagnostic_band) != edge_diagnostic_band or edge_diagnostic_band < 0:
        raise ValueError("edge diagnostic band must be a non-negative integer")
    edge_diagnostic_band = int(edge_diagnostic_band)
    if edge_diagnostic_band and (window - stride) // 2 < edge_diagnostic_band:
        raise ValueError("edge diagnostic band exceeds half the overlap")
    if diagnostic_valid is not None:
        diagnostic_valid = np.asarray(diagnostic_valid, dtype=bool)
        if diagnostic_valid.shape != (height, width):
            raise ValueError("diagnostic validity mask has the wrong shape")
    elif edge_diagnostic_band:
        diagnostic_valid = np.ones((height, width), dtype=bool)
    maximum_edge_distance = (window - stride - 1) // 2
    horizontal_edge = (
        _EdgeEffectAccumulator(maximum_edge_distance, edge_diagnostic_band)
        if edge_diagnostic_band else None)
    vertical_edge = (
        _EdgeEffectAccumulator(maximum_edge_distance, edge_diagnostic_band)
        if edge_diagnostic_band else None)

    weighted_sum = np.zeros((height, width), dtype=np.float32)
    weighted_square_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    contributors = np.zeros((height, width), dtype=np.uint16)
    hard_prediction = np.zeros((height, width), dtype=np.float32)
    hard_weight = np.full((height, width), -1.0, dtype=np.float32)
    records: list[dict[str, int]] = []
    previous_row: dict[int, np.ndarray] = {}
    for y0 in _axis_starts(height, stride):
        current_row: dict[int, np.ndarray] = {}
        left_tile: tuple[int, np.ndarray] | None = None
        for x0 in _axis_starts(width, stride):
            source_height = min(window, height - y0)
            source_width = min(window, width - x0)
            region = adapter.crop_prepared(
                prepared, y0, y0 + source_height, x0, x0 + source_width)
            pad_bottom, pad_right = window - source_height, window - source_width
            region = _pad_prepared(region, pad_bottom, pad_right, padding)
            if inference_target != window:
                region = _resize_prepared(region, inference_target)
            prediction = np.asarray(adapter.predict_prepared(region), dtype=np.float32)
            if prediction.shape != (inference_target, inference_target):
                raise RuntimeError(
                    f"plugin fixed window returned {prediction.shape}; "
                    f"expected {(inference_target, inference_target)}")
            if inference_target != window:
                prediction = _restore_prediction(prediction, window, realized_scale)
            prediction = prediction[:source_height, :source_width]
            if not np.isfinite(prediction).all():
                raise RuntimeError("plugin fixed window contains non-finite disparity")
            full_tile = source_height == window and source_width == window
            if edge_diagnostic_band and full_tile:
                if left_tile is not None and x0 - left_tile[0] == stride:
                    _, left_prediction = left_tile
                    overlap_width = window - stride
                    left_values = left_prediction[:, stride:]
                    right_values = prediction[:, :overlap_width]
                    local = np.arange(overlap_width, dtype=np.int64)
                    edge_distance = np.minimum(
                        window - 1 - (stride + local), local)
                    valid = diagnostic_valid[
                        y0:y0 + window, x0:x0 + overlap_width]
                    horizontal_edge.update(
                        left_values - right_values, edge_distance, 1, valid)
                above_prediction = previous_row.get(x0)
                if above_prediction is not None:
                    overlap_height = window - stride
                    upper_values = above_prediction[stride:, :]
                    lower_values = prediction[:overlap_height, :]
                    local = np.arange(overlap_height, dtype=np.int64)
                    edge_distance = np.minimum(
                        window - 1 - (stride + local), local)
                    valid = diagnostic_valid[
                        y0:y0 + overlap_height, x0:x0 + window]
                    vertical_edge.update(
                        upper_values - lower_values, edge_distance, 0, valid)
            wy = _axis_weight(height, y0, source_height, window, stride, guard)
            wx = _axis_weight(width, x0, source_width, window, stride, guard)
            weight = wy[:, None] * wx[None, :]
            target = np.s_[y0:y0 + source_height, x0:x0 + source_width]
            weighted_sum[target] += weight * prediction
            weighted_square_sum[target] += weight * np.square(prediction)
            weight_sum[target] += weight
            contributors[target] += (weight > 0).astype(np.uint16)
            replace = weight > hard_weight[target]
            hard_prediction[target][replace] = prediction[replace]
            hard_weight[target][replace] = weight[replace]
            records.append({
                "y": y0, "x": x0, "source_height": source_height,
                "source_width": source_width, "pad_bottom": pad_bottom,
                "pad_right": pad_right,
            })
            left_tile = (x0, prediction) if full_tile else None
            if full_tile:
                current_row[x0] = prediction
        previous_row = current_row
    if np.any(weight_sum <= 0):
        raise RuntimeError("fixed-window plan left source pixels uncovered")
    feather_prediction = weighted_sum / weight_sum
    variance = np.maximum(
        weighted_square_sum / weight_sum - np.square(feather_prediction), 0.0)
    spread = np.sqrt(variance, dtype=np.float32)
    overlap = contributors > 1
    finite_spread = spread[overlap]
    spread_summary = {
        "count": int(finite_spread.size),
        "median": float(np.median(finite_spread)) if finite_spread.size else None,
        "q90": float(np.quantile(finite_spread, 0.90)) if finite_spread.size else None,
        "q95": float(np.quantile(finite_spread, 0.95)) if finite_spread.size else None,
        "q99": float(np.quantile(finite_spread, 0.99)) if finite_spread.size else None,
        "max": float(np.max(finite_spread)) if finite_spread.size else None,
    }
    report = {
        "mode": "fixed_overlap",
        "merge": merge,
        "source_shape": [height, width],
        "inference_shape": [window, window],
        "model_inference_shape": [inference_target, inference_target],
        "model_inference_scale": realized_scale,
        "disparity_scale_restoration": (
            "float32 bilinear then divide by exact horizontal scale"
            if inference_target != window else "identity"),
        "stride": stride,
        "guard": guard,
        "padding": padding,
        "window_count": len(records),
        "padded_window_count": sum(
            item["pad_bottom"] > 0 or item["pad_right"] > 0 for item in records),
        "minimum_contributors": int(contributors.min()),
        "maximum_contributors": int(contributors.max()),
        "overlap_spread_px": spread_summary,
        "windows": records,
    }
    if edge_diagnostic_band:
        report["edge_effect"] = {
            "validity": "left_valid AND right_valid at the same rectified pixel",
            "padded_window_pairs_excluded": True,
            "horizontal": horizontal_edge.report(),
            "vertical": vertical_edge.report(),
            "combined": horizontal_edge.combine(vertical_edge).report(),
        }
    prediction = feather_prediction if merge == "feather" else hard_prediction
    return prediction.astype(np.float32, copy=False), report, spread


def disparity_aware_predict(
    adapter,
    prepared,
    height: int,
    width: int,
    *,
    window: int,
    core: int,
    stride: int,
    reserve: int,
    feather_pixels: int | None = None,
    disparity_min: float,
    disparity_max: float,
    padding: str = "reflect",
    merge: str = "feather",
    inference_scale: float = 1.0,
    diagnostic_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Run exact windows and fuse only disparity-safe centered core regions."""
    plan = StereoTilePlan.build(
        (height, width), window=window, core=core, stride=stride,
        reserve=reserve, disparity_min=disparity_min,
        disparity_max=disparity_max, feather_pixels=feather_pixels,
        padding=padding, merge=merge)
    if not np.isfinite(inference_scale) or not 0 < inference_scale <= 1:
        raise ValueError("stereo-tile inference scale must be in (0, 1]")
    inference_target = int(round(plan.window * float(inference_scale)))
    if inference_target < 128 or inference_target % 64:
        raise ValueError(
            "scaled stereo-tile side must be at least 128 and divisible by 64")
    realized_scale = inference_target / plan.window
    accumulator = TileAccumulator(plan)
    for tile in plan.tiles:
        region = _stereo_tile_prepared(adapter, prepared, tile, padding)
        if inference_target != plan.window:
            region = _resize_prepared(region, inference_target)
        prediction = np.asarray(adapter.predict_prepared(region), dtype=np.float32)
        if prediction.shape != (inference_target, inference_target):
            raise RuntimeError(
                f"plugin stereo tile returned {prediction.shape}; "
                f"expected {(inference_target, inference_target)}")
        if inference_target != plan.window:
            prediction = _restore_prediction(
                prediction, plan.window, realized_scale)
        accumulator.add(tile, prediction)
    prediction, spread, contributors = accumulator.finish()
    if not np.isfinite(prediction).all():
        raise RuntimeError("DL stereo tiling left source pixels without a prediction")
    report = plan.report(
        contributors=contributors, spread=spread,
        spread_valid=diagnostic_valid)
    report.update({
        "inference_shape": [plan.window, plan.window],
        "model_inference_shape": [inference_target, inference_target],
        "model_inference_scale": realized_scale,
        "disparity_scale_restoration": (
            "float32 bilinear then divide by exact horizontal scale"
            if inference_target != plan.window else "identity"),
    })
    return prediction.astype(np.float32, copy=False), report, spread


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PluginSpec:
    root: Path
    name: str
    version: str
    adapter: str
    checkpoint: Path
    config: Path | None
    checkpoint_sha256: str | None
    metadata: dict[str, Any]

    @classmethod
    def load(cls, plugin_dir: Path) -> "PluginSpec":
        root = Path(plugin_dir).resolve()
        manifest = root / "plugin.json"
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        required = {"schema_version", "name", "version", "adapter", "checkpoint"}
        missing = required - raw.keys()
        if missing:
            raise ValueError(f"{manifest}: missing {sorted(missing)}")
        if raw["schema_version"] != 1:
            raise ValueError(f"unsupported plugin schema: {raw['schema_version']}")
        config = root / raw["config"] if raw.get("config") else None
        return cls(
            root=root,
            name=str(raw["name"]),
            version=str(raw["version"]),
            adapter=str(raw["adapter"]),
            checkpoint=(root / raw["checkpoint"]).resolve(),
            config=config.resolve() if config else None,
            checkpoint_sha256=(str(raw["checkpoint_sha256"]).lower()
                               if raw.get("checkpoint_sha256") else None),
            metadata=dict(raw.get("metadata", {})),
        )

    def validate(self) -> str:
        try:
            adapter_file, _ = self.adapter.split(":", 1)
        except ValueError as exc:
            raise ValueError(f"invalid plugin adapter reference: {self.adapter!r}") from exc
        required = [self.root / adapter_file, self.checkpoint]
        if self.config is not None:
            required.append(self.config)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"plugin {self.name} is incomplete: {missing}")
        actual = file_sha256(self.checkpoint)
        if self.checkpoint_sha256 and actual != self.checkpoint_sha256:
            raise ValueError(f"checkpoint checksum mismatch for {self.name}")
        return actual

    def instantiate(self):
        adapter_file, class_name = self.adapter.split(":", 1)
        path = self.root / adapter_file
        module_name = f"fsp3d_plugin_{self.root.name.replace('-', '_')}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return getattr(module, class_name)(self)


def tiled_predict(adapter, prepared, height: int, width: int,
                  core: int, context: int) -> np.ndarray:
    """Predict an original-grid field with overlap context and core-only stitching."""
    if core <= 0:
        return np.asarray(adapter.predict_prepared(prepared), dtype=np.float32)
    required = max(abs(float(adapter.min_disp)), abs(float(adapter.max_disp)))
    if context < required:
        raise ValueError(
            f"tile_context={context} does not cover adapter disparity range {required:g}")
    output = np.empty((height, width), dtype=np.float32)
    for y0 in range(0, height, core):
        for x0 in range(0, width, core):
            y1, x1 = min(y0 + core, height), min(x0 + core, width)
            ey0, ex0 = max(0, y0 - context), max(0, x0 - context)
            ey1, ex1 = min(height, y1 + context), min(width, x1 + context)
            region = adapter.crop_prepared(prepared, ey0, ey1, ex0, ex1)
            prediction = np.asarray(adapter.predict_prepared(region), dtype=np.float32)
            expected = (ey1 - ey0, ex1 - ex0)
            if prediction.shape != expected:
                raise RuntimeError(
                    f"plugin tile returned {prediction.shape}; expected {expected}")
            output[y0:y1, x0:x1] = prediction[
                y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0]
    return output
