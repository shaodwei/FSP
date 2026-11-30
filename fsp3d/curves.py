"""Fast exact evaluation of the rectified-to-original curve family.

The rectifier models the map from rectified `(u, v)` to original image `(x, y)`
as a quadratic in `u` whose three coefficient pairs are linearly interpolated
between row anchors:

    x(u, v) = a0(v) + a1(v)*t + a2(v)*t^2 ,   t = (u - u_center) / u_scale

`CurveLibrary.evaluate` interpolates the coefficients **per point**: a
searchsorted, two fancy-index gathers and three full-size temporaries of shape
`(n, 2, 3)` on every call. Every point a stereo pair triangulates sits on an
integer rectified row, so that interpolation has at most `height` distinct
results and can be done once per pair instead of once per point per variant.

Only the interpolation moves. The final contraction stays the same `np.einsum`
call on an array of the same shape, layout and values, so the result is bit
identical to the reference -- `tests/test_curves.py` asserts exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RowCurves:
    """Curve coefficients interpolated once for every integer rectified row."""

    coefficients: np.ndarray       # (height, 2, 3), NaN outside the anchor span
    u_center: float
    u_scale: float
    u_min: float
    u_max: float

    @classmethod
    def build(cls, library, height: int) -> "RowCurves":
        anchors = library.anchors_v
        rows = np.arange(height, dtype=np.float64)
        coefficients = np.full((height, 2, 3), np.nan, dtype=np.float64)
        supported = (rows >= anchors[0]) & (rows <= anchors[-1])
        if np.any(supported):
            v = rows[supported]
            index = np.clip(np.searchsorted(anchors, v, side="right") - 1, 0, len(anchors) - 2)
            alpha = (v - anchors[index]) / (anchors[index + 1] - anchors[index])
            coefficients[supported] = (
                library.coefficients[index] * (1 - alpha[:, None, None])
                + library.coefficients[index + 1] * alpha[:, None, None]
            )
        return cls(coefficients, float(library.u_center), float(library.u_scale),
                   float(library.u_min), float(library.u_max))

    def evaluate(self, u: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Original `(x, y)` for rectified column `u` on integer row `rows`."""
        with np.errstate(invalid="ignore", over="ignore"):
            t = (u - self.u_center) / self.u_scale
            basis = np.column_stack((np.ones_like(t), t, t * t))
            result = np.einsum("nij,nj->ni", self.coefficients[rows], basis)
        result[~(np.isfinite(u) & (u >= self.u_min) & (u <= self.u_max))] = np.nan
        return result


def identity_rect_affine(mapping, side: str) -> bool:
    """True when the rectified frame is the curve frame, so rows stay integers."""
    affine = mapping.left_rect_affine if side == "left" else mapping.right_rect_affine
    return bool(np.array_equal(np.asarray(affine, dtype=np.float64), np.eye(3)))
