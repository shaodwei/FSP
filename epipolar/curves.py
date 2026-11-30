from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coordinates import points_xy


def residual_statistics(values) -> dict:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return {"count": 0}
    absolute = np.abs(data)
    return {
        "count": int(data.size),
        "mean_abs_px": float(np.mean(absolute)),
        "median_abs_px": float(np.median(absolute)),
        "p90_abs_px": float(np.percentile(absolute, 90)),
        "p95_abs_px": float(np.percentile(absolute, 95)),
        "max_abs_px": float(np.max(absolute)),
        "rmse_px": float(np.sqrt(np.mean(data * data))),
    }


def fit_parametric_curve(
    output_u,
    source_xy,
    *,
    u_center: float,
    u_scale: float,
    degree: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(output_u, dtype=np.float64)
    p = points_xy(source_xy)
    valid = np.isfinite(u) & np.all(np.isfinite(p), axis=1)
    if np.count_nonzero(valid) < degree + 1:
        raise ValueError("not enough finite curve controls")
    t = (u[valid] - u_center) / u_scale
    design = np.column_stack((np.ones_like(t), t, t * t))[:, : degree + 1]
    coeff = np.zeros((2, 3), dtype=np.float64)
    coeff[:, : degree + 1] = np.linalg.lstsq(design, p[valid], rcond=None)[0].T
    fitted = design @ coeff[:, : degree + 1].T
    tangent = np.column_stack(
        (
            coeff[0, 1] + 2 * coeff[0, 2] * t,
            coeff[1, 1] + 2 * coeff[1, 2] * t,
        )
    )
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 1e-15)
    orthogonal = np.sum((p[valid] - fitted) * normal, axis=1)
    return coeff, orthogonal


@dataclass(frozen=True)
class CurveLibrary:
    anchors_v: np.ndarray
    coefficients: np.ndarray
    u_center: float
    u_scale: float
    u_min: float
    u_max: float
    fallback: np.ndarray

    def __post_init__(self) -> None:
        anchors = np.asarray(self.anchors_v, dtype=np.float64)
        coeff = np.asarray(self.coefficients, dtype=np.float64)
        fallback = np.asarray(self.fallback, dtype=bool)
        if anchors.ndim != 1 or len(anchors) < 2 or np.any(np.diff(anchors) <= 0):
            raise ValueError("anchors_v must be a strictly increasing vector")
        if coeff.shape != (len(anchors), 2, 3):
            raise ValueError("coefficients must have shape (K, 2, 3)")
        if fallback.shape != anchors.shape:
            raise ValueError("fallback must have shape (K,)")
        if self.u_scale <= 0 or self.u_max <= self.u_min:
            raise ValueError("invalid u normalization/domain")
        object.__setattr__(self, "anchors_v", anchors)
        object.__setattr__(self, "coefficients", coeff)
        object.__setattr__(self, "fallback", fallback)

    def _interval(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        index = np.searchsorted(self.anchors_v, v, side="right") - 1
        index = np.clip(index, 0, len(self.anchors_v) - 2)
        span = self.anchors_v[index + 1] - self.anchors_v[index]
        alpha = (v - self.anchors_v[index]) / span
        return index, alpha, span

    def evaluate(self, u, v) -> np.ndarray:
        u, v = np.broadcast_arrays(
            np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        )
        flat_u, flat_v = u.ravel(), v.ravel()
        result = np.full((flat_u.size, 2), np.nan, dtype=np.float64)
        valid = (
            np.isfinite(flat_u)
            & np.isfinite(flat_v)
            & (flat_u >= self.u_min)
            & (flat_u <= self.u_max)
            & (flat_v >= self.anchors_v[0])
            & (flat_v <= self.anchors_v[-1])
        )
        if np.any(valid):
            idx, alpha, _ = self._interval(flat_v[valid])
            coeff = (
                self.coefficients[idx] * (1 - alpha[:, None, None])
                + self.coefficients[idx + 1] * alpha[:, None, None]
            )
            t = (flat_u[valid] - self.u_center) / self.u_scale
            basis = np.column_stack((np.ones_like(t), t, t * t))
            result[valid] = np.einsum("nij,nj->ni", coeff, basis)
        return result.reshape(u.shape + (2,))

    def derivatives(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        u, v = np.broadcast_arrays(
            np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        )
        flat_u, flat_v = u.ravel(), v.ravel()
        du = np.full((flat_u.size, 2), np.nan, dtype=np.float64)
        dv = np.full_like(du, np.nan)
        valid = (
            np.isfinite(flat_u)
            & np.isfinite(flat_v)
            & (flat_u >= self.u_min)
            & (flat_u <= self.u_max)
            & (flat_v >= self.anchors_v[0])
            & (flat_v <= self.anchors_v[-1])
        )
        if np.any(valid):
            idx, alpha, span = self._interval(flat_v[valid])
            c0, c1 = self.coefficients[idx], self.coefficients[idx + 1]
            coeff = c0 * (1 - alpha[:, None, None]) + c1 * alpha[:, None, None]
            t = (flat_u[valid] - self.u_center) / self.u_scale
            dbasis = np.column_stack((np.zeros_like(t), np.ones_like(t), 2 * t))
            basis = np.column_stack((np.ones_like(t), t, t * t))
            du[valid] = np.einsum("nij,nj->ni", coeff, dbasis) / self.u_scale
            dv[valid] = np.einsum("nij,nj->ni", c1 - c0, basis) / span[:, None]
        shape = u.shape + (2,)
        return du.reshape(shape), dv.reshape(shape)

    def invert(self, source_xy, initial_uv, *, iterations: int = 10) -> np.ndarray:
        target = points_xy(source_xy)
        uv = points_xy(initial_uv).copy()
        active = np.all(np.isfinite(target), axis=1) & np.all(np.isfinite(uv), axis=1)
        for _ in range(iterations):
            if not np.any(active):
                break
            ids = np.flatnonzero(active)
            predicted = self.evaluate(uv[ids, 0], uv[ids, 1])
            du, dv = self.derivatives(uv[ids, 0], uv[ids, 1])
            error = predicted - target[ids]
            det = du[:, 0] * dv[:, 1] - dv[:, 0] * du[:, 1]
            good = np.all(np.isfinite(error), axis=1) & np.isfinite(det) & (np.abs(det) > 1e-10)
            active[ids[~good]] = False
            if not np.any(good):
                continue
            gid = ids[good]
            ex, ey = error[good, 0], error[good, 1]
            step_u = (dv[good, 1] * ex - dv[good, 0] * ey) / det[good]
            step_v = (-du[good, 1] * ex + du[good, 0] * ey) / det[good]
            step = np.column_stack((step_u, step_v))
            length = np.linalg.norm(step, axis=1)
            step *= np.minimum(1.0, 25.0 / np.maximum(length, 1e-15))[:, None]
            uv[gid] -= step
        residual = np.linalg.norm(self.evaluate(uv[:, 0], uv[:, 1]) - target, axis=1)
        valid = (
            active
            & np.isfinite(residual)
            & (residual <= 0.05)
            & (uv[:, 0] >= self.u_min)
            & (uv[:, 0] <= self.u_max)
            & (uv[:, 1] >= self.anchors_v[0])
            & (uv[:, 1] <= self.anchors_v[-1])
        )
        uv[~valid] = np.nan
        return uv

    def determinant(self, u, v) -> np.ndarray:
        du, dv = self.derivatives(u, v)
        return du[..., 0] * dv[..., 1] - dv[..., 0] * du[..., 1]

