"""Disparity-aware stereo tiling shared by classical and learned matchers.

The matcher sees a larger, exact-size context window while only a centered trusted
region is allowed to contribute to the original rectified grid.  The horizontal
context is validated against the complete disparity interval, leaving an explicit
reserve beyond every reachable correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np


# Named policies are deliberately matcher-neutral.  The same resolved geometry is
# consumed by MGM/SGM and every DL plugin; only the matcher's disparity interval is
# supplied at validation time.
STEREO_TILING_PROFILES: dict[str, dict[str, int | str]] = {
    "accuracy_first": {
        "stereo_tile_window": 1024,
        "stereo_tile_core": 512,
        "stereo_tile_stride": 256,
        "stereo_tile_reserve": 128,
        "stereo_tile_feather_pixels": 256,
        "stereo_tile_padding": "reflect",
        "stereo_tile_merge": "feather",
    },
    "balanced": {
        "stereo_tile_window": 1024,
        "stereo_tile_core": 640,
        "stereo_tile_stride": 384,
        "stereo_tile_reserve": 64,
        "stereo_tile_feather_pixels": 128,
        "stereo_tile_padding": "reflect",
        "stereo_tile_merge": "feather",
    },
}


def resolve_stereo_tiling_profile(name: str) -> dict[str, int | str]:
    """Return an isolated concrete parameter mapping for one named policy."""
    normalized = str(name).strip().lower().replace("-", "_")
    aliases = {"precision": "accuracy_first", "full_precision": "accuracy_first"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in STEREO_TILING_PROFILES:
        choices = ", ".join(sorted(STEREO_TILING_PROFILES))
        raise ValueError(f"unknown stereo_tile_profile {name!r}; choose {choices}")
    return dict(STEREO_TILING_PROFILES[normalized])


@dataclass(frozen=True)
class StereoTile:
    index: int
    row: int
    column: int
    core_y0: int
    core_y1: int
    core_x0: int
    core_x1: int
    input_y0: int
    input_y1: int
    input_x0: int
    input_x1: int
    source_y0: int
    source_y1: int
    source_x0: int
    source_x1: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int

    @property
    def local_core(self) -> tuple[slice, slice]:
        return (
            slice(self.core_y0 - self.input_y0, self.core_y1 - self.input_y0),
            slice(self.core_x0 - self.input_x0, self.core_x1 - self.input_x0),
        )

    @property
    def output(self) -> tuple[slice, slice]:
        return (slice(self.core_y0, self.core_y1), slice(self.core_x0, self.core_x1))

    def record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "grid": [self.row, self.column],
            "core": [self.core_y0, self.core_y1, self.core_x0, self.core_x1],
            "input": [self.input_y0, self.input_y1, self.input_x0, self.input_x1],
            "source": [self.source_y0, self.source_y1,
                       self.source_x0, self.source_x1],
            "padding": [self.pad_top, self.pad_bottom,
                        self.pad_left, self.pad_right],
        }


def _axis_starts(length: int, core: int, stride: int) -> list[int]:
    """Cover an axis without creating a final mostly-synthetic core.

    The grid remains regular through the interior.  Its final start is anchored to
    the real boundary, replacing a nearly coincident regular start when necessary.
    """
    if min(length, core, stride) <= 0 or stride > core:
        raise ValueError("axis length/core/stride must be positive and stride <= core")
    if length <= core:
        return [0]
    end = length - core
    starts = list(range(0, end + 1, stride))
    if starts[-1] != end:
        can_replace_without_gap = len(starts) == 1 or end - starts[-2] <= core
        if (len(starts) > 1 and end - starts[-1] < stride / 2
                and can_replace_without_gap):
            starts[-1] = end
        else:
            starts.append(end)
    if any(right <= left or right - left > core
           for left, right in zip(starts, starts[1:])):
        raise RuntimeError("stereo tiling axis plan contains a gap or duplicate")
    return starts


@dataclass(frozen=True)
class StereoTilePlan:
    height: int
    width: int
    window: int
    core: int
    stride: int
    reserve: int
    feather_pixels: int
    disparity_min: float
    disparity_max: float
    padding: str
    merge: str
    margin_before: int
    margin_after: int
    y_starts: tuple[int, ...]
    x_starts: tuple[int, ...]
    tiles: tuple[StereoTile, ...]

    @classmethod
    def build(
        cls,
        shape: tuple[int, int],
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
    ) -> "StereoTilePlan":
        height, width = map(int, shape)
        integer_values = {
            "window": window, "core": core, "stride": stride, "reserve": reserve}
        if feather_pixels is not None:
            integer_values["feather_pixels"] = feather_pixels
        for name, value in integer_values.items():
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"stereo {name} must be a non-negative integer")
        window, core, stride, reserve = map(int, (window, core, stride, reserve))
        feather_pixels = min(128, core) if feather_pixels is None else int(feather_pixels)
        if height <= 0 or width <= 0:
            raise ValueError("stereo source shape must be positive")
        if window < 128 or window % 64:
            raise ValueError("stereo tile window must be >=128 and divisible by 64")
        if not 0 < core < window or not 0 < stride <= core:
            raise ValueError("stereo tile requires 0 < stride <= core < window")
        if (window - core) % 2:
            raise ValueError("stereo tile window-core difference must be even")
        if merge not in {"hard", "feather"}:
            raise ValueError("stereo tile merge must be hard or feather")
        if merge == "feather" and stride == core:
            raise ValueError("stereo feather merge requires overlapping trusted cores")
        if merge == "feather" and not 0 < feather_pixels <= core:
            raise ValueError(
                "stereo feather_pixels must be positive and no larger than the core")
        if padding not in {"reflect", "replicate", "constant"}:
            raise ValueError("stereo tile padding must be reflect, replicate, or constant")
        low, high = float(disparity_min), float(disparity_max)
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("stereo tile disparity interval is invalid")
        before = (window - core) // 2
        after = window - core - before
        required_left = ceil(max(0.0, -low)) + reserve
        required_right = ceil(max(0.0, high)) + reserve
        if before < required_left or after < required_right:
            raise ValueError(
                "stereo tile context does not cover disparity range plus reserve: "
                f"margins=({before},{after}), required=({required_left},{required_right})")
        if min(before, after) < reserve:
            raise ValueError("stereo tile vertical context is smaller than reserve")

        y_starts = tuple(_axis_starts(height, core, stride))
        x_starts = tuple(_axis_starts(width, core, stride))
        tiles: list[StereoTile] = []
        for row, y0 in enumerate(y_starts):
            for column, x0 in enumerate(x_starts):
                y1, x1 = min(height, y0 + core), min(width, x0 + core)
                iy0, ix0 = y0 - before, x0 - before
                iy1, ix1 = iy0 + window, ix0 + window
                sy0, sx0 = max(0, iy0), max(0, ix0)
                sy1, sx1 = min(height, iy1), min(width, ix1)
                tiles.append(StereoTile(
                    index=len(tiles), row=row, column=column,
                    core_y0=y0, core_y1=y1, core_x0=x0, core_x1=x1,
                    input_y0=iy0, input_y1=iy1, input_x0=ix0, input_x1=ix1,
                    source_y0=sy0, source_y1=sy1, source_x0=sx0, source_x1=sx1,
                    pad_top=sy0 - iy0, pad_bottom=iy1 - sy1,
                    pad_left=sx0 - ix0, pad_right=ix1 - sx1,
                ))
        return cls(
            height=height, width=width, window=window, core=core,
            stride=stride, reserve=reserve, feather_pixels=feather_pixels,
            disparity_min=low,
            disparity_max=high, padding=padding, merge=merge,
            margin_before=before, margin_after=after,
            y_starts=y_starts, x_starts=x_starts, tiles=tuple(tiles))

    def report(self, *, contributors: np.ndarray | None = None,
               spread: np.ndarray | None = None,
               spread_valid: np.ndarray | None = None) -> dict[str, Any]:
        left_search = ceil(max(0.0, -self.disparity_min))
        right_search = ceil(max(0.0, self.disparity_max))
        report: dict[str, Any] = {
            "mode": "disparity_aware_center_core",
            "source_shape": [self.height, self.width],
            "input_shape": [self.window, self.window],
            "trusted_core_shape": [self.core, self.core],
            "requested_stride": self.stride,
            "realized_y_gaps": [b - a for a, b in zip(self.y_starts, self.y_starts[1:])],
            "realized_x_gaps": [b - a for a, b in zip(self.x_starts, self.x_starts[1:])],
            "context_margins": {
                "top": self.margin_before, "bottom": self.margin_after,
                "left": self.margin_before, "right": self.margin_after,
            },
            "disparity_interval": [self.disparity_min, self.disparity_max],
            "correspondence_reach": {"left": left_search, "right": right_search},
            "context_beyond_correspondence": {
                "left": self.margin_before - left_search,
                "right": self.margin_after - right_search,
                "vertical": min(self.margin_before, self.margin_after),
                "required_reserve": self.reserve,
            },
            "padding": self.padding,
            "merge": self.merge,
            "feather_pixels": self.feather_pixels if self.merge == "feather" else 0,
            "feather_policy": (
                "limited smoothstep transition centered on each trusted-core seam; "
                "outside the band one tile dominates, with epsilon-weight fallback "
                "for invalid primary predictions"
                if self.merge == "feather" else "maximum-confidence trusted core"),
            "tile_grid": [len(self.y_starts), len(self.x_starts)],
            "tile_count": len(self.tiles),
            "padded_tile_count": sum(any((tile.pad_top, tile.pad_bottom,
                                           tile.pad_left, tile.pad_right))
                                     for tile in self.tiles),
            "padding_policy": (
                "synthetic context is temporary; only real-grid trusted-core pixels "
                "may contribute and final left/right validity is applied after merge"),
            "windows": [tile.record() for tile in self.tiles],
        }
        if contributors is not None:
            report["contributors"] = {
                "minimum": int(contributors.min()),
                "maximum": int(contributors.max()),
                "overlap_pixel_count": int(np.count_nonzero(contributors > 1)),
            }
        if spread is not None:
            selection = np.isfinite(spread) & (contributors > 1)
            if spread_valid is not None:
                spread_valid = np.asarray(spread_valid, dtype=bool)
                if spread_valid.shape != spread.shape:
                    raise ValueError("stereo spread validity has the wrong shape")
                selection &= spread_valid
            values = spread[selection]
            report["overlap_spread_px"] = {
                "count": int(values.size),
                "validity": ("supplied real-data mask" if spread_valid is not None
                             else "all finite contributors"),
                **({
                    "median": float(np.median(values)),
                    "q90": float(np.quantile(values, .90)),
                    "q95": float(np.quantile(values, .95)),
                    "q99": float(np.quantile(values, .99)),
                    "max": float(np.max(values)),
                } if values.size else {
                    "median": None, "q90": None, "q95": None,
                    "q99": None, "max": None,
                }),
            }
        return report


def pad_spatial(array: np.ndarray, tile: StereoTile, mode: str,
                *, constant: float = 0.0) -> np.ndarray:
    """Extract one real source window and pad only its temporary context."""
    source = np.asarray(array)[..., tile.source_y0:tile.source_y1,
                               tile.source_x0:tile.source_x1]
    return pad_source_window(source, tile, mode, constant=constant)


def pad_source_window(source: np.ndarray, tile: StereoTile, mode: str,
                      *, constant: float = 0.0) -> np.ndarray:
    """Pad an already extracted real source window to the matcher input size."""
    source = np.asarray(source)
    numpy_mode = "edge" if mode == "replicate" else mode
    if numpy_mode == "reflect" and (source.shape[-2] <= 1 or source.shape[-1] <= 1):
        numpy_mode = "edge"
    padding = ((0, 0),) * (source.ndim - 2) + (
        (tile.pad_top, tile.pad_bottom), (tile.pad_left, tile.pad_right))
    kwargs = {"constant_values": constant} if numpy_mode == "constant" else {}
    result = np.pad(source, padding, mode=numpy_mode, **kwargs)
    expected = (tile.input_y1 - tile.input_y0, tile.input_x1 - tile.input_x0)
    if result.shape[-2:] != expected:
        raise RuntimeError(f"padded stereo tile has {result.shape[-2:]}, expected {expected}")
    return result


def _smoothstep(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def _axis_weight(starts: tuple[int, ...], position: int, count: int,
                 core: int, feather_pixels: int) -> np.ndarray:
    coordinates = np.arange(count, dtype=np.float32) + starts[position]
    weight = np.ones(count, dtype=np.float32)
    if position:
        previous_end = starts[position - 1] + core
        overlap = previous_end - starts[position]
        if overlap > 0:
            transition = min(feather_pixels, overlap)
            seam = (starts[position] + previous_end) / 2.0
            transition_start = seam - transition / 2.0
            weight *= _smoothstep(
                (coordinates + .5 - transition_start) / float(transition))
    if position + 1 < len(starts):
        current_end = starts[position] + core
        overlap = current_end - starts[position + 1]
        if overlap > 0:
            transition = min(feather_pixels, overlap)
            seam = (starts[position + 1] + current_end) / 2.0
            transition_start = seam - transition / 2.0
            weight *= 1.0 - _smoothstep(
                (coordinates + .5 - transition_start) / float(transition))
    # A non-primary overlapping tile remains an effectively zero-cost fallback if
    # the primary matcher result is invalid.  This prevents holes without widening
    # the visible blend band.
    return np.maximum(weight, np.finfo(np.float32).eps)


class TileAccumulator:
    """Bounded full-grid fusion state for trusted tile-core predictions."""

    def __init__(self, plan: StereoTilePlan) -> None:
        self.plan = plan
        shape = (plan.height, plan.width)
        self.weighted_sum = np.zeros(shape, np.float32)
        self.weighted_square_sum = np.zeros(shape, np.float32)
        self.weight_sum = np.zeros(shape, np.float32)
        self.contributors = np.zeros(shape, np.uint32)
        self.hard = np.full(shape, np.nan, np.float32)
        self.hard_weight = np.full(shape, -1.0, np.float32)

    def add(self, tile: StereoTile, prediction: np.ndarray,
            valid: np.ndarray | None = None) -> None:
        prediction = np.asarray(prediction, dtype=np.float32)
        expected = (self.plan.window, self.plan.window)
        if prediction.shape != expected:
            raise RuntimeError(f"stereo tile returned {prediction.shape}; expected {expected}")
        core = prediction[tile.local_core]
        finite = np.isfinite(core)
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            if valid.shape == expected:
                valid = valid[tile.local_core]
            if valid.shape != core.shape:
                raise ValueError("stereo tile validity has the wrong shape")
            finite &= valid
        wy = _axis_weight(
            self.plan.y_starts, tile.row, tile.core_y1 - tile.core_y0,
            self.plan.core, self.plan.feather_pixels)
        wx = _axis_weight(
            self.plan.x_starts, tile.column, tile.core_x1 - tile.core_x0,
            self.plan.core, self.plan.feather_pixels)
        weight = wy[:, None] * wx[None, :]
        weight = np.where(finite, weight, 0.0).astype(np.float32, copy=False)
        target = tile.output
        safe = np.where(finite, core, 0.0)
        self.weighted_sum[target] += weight * safe
        self.weighted_square_sum[target] += weight * np.square(safe)
        self.weight_sum[target] += weight
        self.contributors[target] += (weight > 0).astype(np.uint16)
        replace = (weight > self.hard_weight[target]) & finite
        self.hard[target][replace] = core[replace]
        self.hard_weight[target][replace] = weight[replace]

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        covered = self.weight_sum > 0
        feather = np.full(self.weight_sum.shape, np.nan, np.float32)
        np.divide(self.weighted_sum, self.weight_sum, out=feather, where=covered)
        second = np.zeros_like(feather)
        np.divide(self.weighted_square_sum, self.weight_sum,
                  out=second, where=covered)
        variance = np.maximum(second - np.square(np.nan_to_num(feather)), 0.0)
        spread = np.sqrt(variance, dtype=np.float32)
        spread[~covered] = np.nan
        prediction = feather if self.plan.merge == "feather" else self.hard
        return prediction, spread, self.contributors


def validate_complete_coverage(plan: StereoTilePlan) -> None:
    """Cheap geometry-only gate used by configuration and tests."""
    coverage = np.zeros((plan.height, plan.width), dtype=np.uint16)
    for tile in plan.tiles:
        coverage[tile.output] += 1
    if np.any(coverage == 0):
        raise RuntimeError("stereo tile plan leaves original-grid pixels uncovered")
