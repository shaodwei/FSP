from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def points_xy(values) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("coordinates must have shape (N, 2) in (x, y) order")
    return points


@dataclass(frozen=True)
class PixelWindow:
    x0: float
    y0: float
    width: int
    height: int

    @classmethod
    def from_dict(cls, value: dict, width: int, height: int) -> "PixelWindow":
        return cls(
            float(value.get("x0", 0)),
            float(value.get("y0", 0)),
            int(value.get("width", width)),
            int(value.get("height", height)),
        )

    def to_dict(self) -> dict:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "width": self.width,
            "height": self.height,
        }

    def exterior_corners(self) -> np.ndarray:
        return np.asarray(
            [
                [-0.5, -0.5],
                [self.width - 0.5, -0.5],
                [-0.5, self.height - 0.5],
                [self.width - 0.5, self.height - 0.5],
            ],
            dtype=np.float64,
        )

    def local_to_rpc(self, values, *, rpc_is_local: bool) -> np.ndarray:
        result = points_xy(values).copy()
        if not rpc_is_local:
            result += np.asarray([self.x0, self.y0])
        return result

    def rpc_to_local(self, values, *, rpc_is_local: bool) -> np.ndarray:
        result = points_xy(values).copy()
        if not rpc_is_local:
            result -= np.asarray([self.x0, self.y0])
        return result


def rpc_is_crop_local(meta: dict) -> bool:
    return bool(
        meta.get("config", {})
        .get("camera_models", {})
        .get("write_local_rpc", False)
    )

