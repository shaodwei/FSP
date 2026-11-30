from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coordinates import PixelWindow, points_xy


def orient_direction(direction) -> np.ndarray:
    result = np.asarray(direction, dtype=np.float64)
    result /= np.linalg.norm(result)
    if result[0] < 0 or (abs(result[0]) < 1e-12 and result[1] < 0):
        result = -result
    return result


@dataclass(frozen=True)
class RigidFrame:
    """Source pixels to center-aligned rotated coordinates."""

    direction: np.ndarray
    normal: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        d = np.asarray(self.direction, dtype=np.float64)
        n = np.asarray(self.normal, dtype=np.float64)
        t = np.asarray(self.translation, dtype=np.float64)
        if d.shape != (2,) or n.shape != (2,) or t.shape != (2,):
            raise ValueError("frame vectors must have shape (2,)")
        if abs(np.linalg.norm(d) - 1) > 1e-8 or abs(np.linalg.norm(n) - 1) > 1e-8:
            raise ValueError("frame axes must be unit length")
        if abs(float(d @ n)) > 1e-8:
            raise ValueError("frame axes must be orthogonal")
        object.__setattr__(self, "direction", d)
        object.__setattr__(self, "normal", n)
        object.__setattr__(self, "translation", t)

    @classmethod
    def from_direction(cls, direction, translation=(0.0, 0.0)) -> "RigidFrame":
        d = orient_direction(direction)
        return cls(d, np.asarray([-d[1], d[0]]), np.asarray(translation, dtype=np.float64))

    def source_to_aligned(self, values) -> np.ndarray:
        p = points_xy(values)
        return np.column_stack((p @ self.direction, p @ self.normal)) + self.translation

    def aligned_to_source(self, values) -> np.ndarray:
        q = points_xy(values) - self.translation
        return q[:, 0, None] * self.direction + q[:, 1, None] * self.normal

    def shifted(self, translation) -> "RigidFrame":
        return RigidFrame(self.direction, self.normal, np.asarray(translation, dtype=np.float64))


@dataclass(frozen=True)
class CanvasBounds:
    min_uv: np.ndarray
    max_uv: np.ndarray
    width: int
    height: int


def common_canvas(
    left_window: PixelWindow,
    right_window: PixelWindow,
    left_frame: RigidFrame,
    right_frame: RigidFrame,
    padding: int,
) -> CanvasBounds:
    projected = np.vstack(
        (
            left_frame.source_to_aligned(left_window.exterior_corners()),
            right_frame.source_to_aligned(right_window.exterior_corners()),
        )
    )
    outer_min = np.floor(np.min(projected, axis=0) - padding)
    outer_max = np.ceil(np.max(projected, axis=0) + padding)
    # Bounds describe pixel exteriors. Centers run from 0 through size-1.
    width = int(round(outer_max[0] - outer_min[0]))
    height = int(round(outer_max[1] - outer_min[1]))
    return CanvasBounds(outer_min, outer_max, width, height)


def axis_samples(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0 or stop < start:
        raise ValueError("invalid sampling interval")
    values = np.arange(start, stop, step, dtype=np.float64)
    if values.size == 0 or not np.isclose(values[0], start):
        values = np.insert(values, 0, start)
    if not np.isclose(values[-1], stop):
        values = np.append(values, stop)
    return values

