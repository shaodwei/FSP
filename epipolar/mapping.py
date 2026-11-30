from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .bounds import RigidFrame
from .coordinates import PixelWindow, points_xy
from .curves import CurveLibrary


@dataclass(frozen=True)
class RectificationMapping:
    left: CurveLibrary
    right: CurveLibrary
    left_frame: RigidFrame
    right_frame: RigidFrame
    canvas_min: np.ndarray
    output_size: tuple[int, int]
    left_window: PixelWindow
    right_window: PixelWindow
    rpc_is_local: bool
    left_rect_affine: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    right_rect_affine: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))

    def __post_init__(self) -> None:
        for name in ("left_rect_affine", "right_rect_affine"):
            matrix = np.asarray(getattr(self, name), dtype=np.float64)
            if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
                raise ValueError(f"{name} must be a finite 3x3 matrix")
            if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-12):
                raise ValueError(f"{name} must be affine")
            if np.linalg.det(matrix[:2, :2]) <= 0:
                raise ValueError(f"{name} must preserve orientation")

    def _library(self, side: str) -> CurveLibrary:
        if side == "left":
            return self.left
        if side == "right":
            return self.right
        raise ValueError("side must be 'left' or 'right'")

    def _frame(self, side: str) -> RigidFrame:
        if side == "left":
            return self.left_frame
        if side == "right":
            return self.right_frame
        raise ValueError("side must be 'left' or 'right'")

    def _window(self, side: str) -> PixelWindow:
        return self.left_window if side == "left" else self.right_window

    def _rect_affine(self, side: str) -> np.ndarray:
        if side == "left":
            return self.left_rect_affine
        if side == "right":
            return self.right_rect_affine
        raise ValueError("side must be 'left' or 'right'")

    @staticmethod
    def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        return points @ matrix[:2, :2].T + matrix[:2, 2]

    def rect_to_original(self, side: str, uv) -> np.ndarray:
        q = points_xy(uv)
        base = self._transform(q, np.linalg.inv(self._rect_affine(side)))
        return self._library(side).evaluate(base[:, 0], base[:, 1])

    def original_to_rect(self, side: str, xy) -> np.ndarray:
        p = points_xy(xy)
        initial = self._frame(side).source_to_aligned(p) - self.canvas_min
        base = self._library(side).invert(p, initial)
        return self._transform(base, self._rect_affine(side))

    def jacobian_determinant(self, side: str, uv) -> np.ndarray:
        """Determinant of final rectified-to-original mapping at ``uv``."""

        q = points_xy(uv)
        affine = self._rect_affine(side)
        inverse = np.linalg.inv(affine)
        base = self._transform(q, inverse)
        determinant = self._library(side).determinant(base[:, 0], base[:, 1])
        return determinant * np.linalg.det(inverse[:2, :2])

    def with_rect_affines(
        self,
        left: np.ndarray,
        right: np.ndarray,
        output_size: tuple[int, int],
    ) -> "RectificationMapping":
        return replace(
            self,
            left_rect_affine=np.asarray(left, dtype=np.float64),
            right_rect_affine=np.asarray(right, dtype=np.float64),
            output_size=tuple(int(value) for value in output_size),
        )

    def rpc_to_rect(self, side: str, xy) -> np.ndarray:
        local = self._window(side).rpc_to_local(xy, rpc_is_local=self.rpc_is_local)
        return self.original_to_rect(side, local)

    def rect_to_rpc(self, side: str, uv) -> np.ndarray:
        local = self.rect_to_original(side, uv)
        return self._window(side).local_to_rpc(local, rpc_is_local=self.rpc_is_local)

    def inside_rect(self, uv) -> np.ndarray:
        points = points_xy(uv)
        width, height = self.output_size
        return (
            np.all(np.isfinite(points), axis=1)
            & (points[:, 0] >= 0) & (points[:, 0] <= width - 1)
            & (points[:, 1] >= 0) & (points[:, 1] <= height - 1)
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        np.savez_compressed(
            path,
            left_anchors=self.left.anchors_v,
            left_coefficients=self.left.coefficients,
            left_fallback=self.left.fallback,
            right_anchors=self.right.anchors_v,
            right_coefficients=self.right.coefficients,
            right_fallback=self.right.fallback,
            u_parameters=np.asarray([self.left.u_center, self.left.u_scale, self.left.u_min, self.left.u_max]),
            left_direction=self.left_frame.direction,
            left_normal=self.left_frame.normal,
            left_translation=self.left_frame.translation,
            right_direction=self.right_frame.direction,
            right_normal=self.right_frame.normal,
            right_translation=self.right_frame.translation,
            canvas_min=self.canvas_min,
            output_size=np.asarray(self.output_size),
            left_window=np.asarray([self.left_window.x0, self.left_window.y0, self.left_window.width, self.left_window.height]),
            right_window=np.asarray([self.right_window.x0, self.right_window.y0, self.right_window.width, self.right_window.height]),
            rpc_is_local=np.asarray(int(self.rpc_is_local)),
            left_rect_affine=self.left_rect_affine,
            right_rect_affine=self.right_rect_affine,
        )
        return path


def load_mapping(path: str | Path) -> RectificationMapping:
    path = Path(path)
    if path.is_dir():
        path /= "curve_parameters.npz"
    with np.load(path) as data:
        center, scale, u_min, u_max = data["u_parameters"]
        def library(prefix: str) -> CurveLibrary:
            return CurveLibrary(
                data[f"{prefix}_anchors"], data[f"{prefix}_coefficients"],
                float(center), float(scale), float(u_min), float(u_max),
                data[f"{prefix}_fallback"],
            )
        lw, rw = data["left_window"], data["right_window"]
        identity = np.eye(3, dtype=np.float64)
        return RectificationMapping(
            library("left"), library("right"),
            RigidFrame(data["left_direction"], data["left_normal"], data["left_translation"]),
            RigidFrame(data["right_direction"], data["right_normal"], data["right_translation"]),
            data["canvas_min"], tuple(int(v) for v in data["output_size"]),
            PixelWindow(float(lw[0]), float(lw[1]), int(lw[2]), int(lw[3])),
            PixelWindow(float(rw[0]), float(rw[1]), int(rw[2]), int(rw[3])),
            bool(data["rpc_is_local"]),
            data["left_rect_affine"] if "left_rect_affine" in data else identity,
            data["right_rect_affine"] if "right_rect_affine" in data else identity,
        )
