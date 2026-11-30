from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

from ._deps import rpcfast
from .coordinates import PixelWindow

gdal.UseExceptions()


def localization_ok(status) -> np.ndarray:
    values = np.asarray(status)
    return (values == 0) | (values == 3)


def _traditional(srs: osr.SpatialReference) -> osr.SpatialReference:
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


@dataclass(frozen=True)
class DEMBlock:
    path: Path
    geotransform: tuple[float, float, float, float, float, float]
    nodata: float | None
    xoff: int
    yoff: int
    data: np.ndarray
    transform: osr.CoordinateTransformation | None
    height_datum: str

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    def _dem_coordinates(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
        if self.transform is None:
            return lon, lat
        shape = lon.shape
        xyz = self.transform.TransformPoints(np.column_stack((lon.ravel(), lat.ravel())).tolist())
        result = np.asarray(xyz, dtype=np.float64)
        return result[:, 0].reshape(shape), result[:, 1].reshape(shape)

    def geo_to_pixel(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._dem_coordinates(lon, lat)
        gt = self.geotransform
        det = gt[1] * gt[5] - gt[2] * gt[4]
        if abs(det) < 1e-30:
            raise ValueError("DEM geotransform is singular")
        dx, dy = x - gt[0], y - gt[3]
        return (gt[5] * dx - gt[2] * dy) / det, (-gt[4] * dx + gt[1] * dy) / det

    def sample(self, lon, lat) -> np.ndarray:
        lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
        shape = lon.shape
        px, py = self.geo_to_pixel(lon.ravel(), lat.ravel())
        x, y = px - self.xoff, py - self.yoff
        ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        result = np.full(x.shape, np.nan, dtype=np.float64)
        inside = (ix >= 0) & (iy >= 0) & (ix + 1 < self.width) & (iy + 1 < self.height)
        positions = np.flatnonzero(inside)
        if positions.size:
            xx, yy = ix[inside], iy[inside]
            values = np.column_stack((
                self.data[yy, xx], self.data[yy, xx + 1],
                self.data[yy + 1, xx], self.data[yy + 1, xx + 1],
            )).astype(np.float64)
            valid = np.all(np.isfinite(values), axis=1)
            if self.nodata is not None and np.isfinite(self.nodata):
                valid &= np.all(values != self.nodata, axis=1)
            fx, fy = x[inside] - xx, y[inside] - yy
            weights = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
            result[positions[valid]] = np.sum(values[valid] * weights[valid], axis=1)
        return result.reshape(shape)

    def valid_values(self) -> np.ndarray:
        values = np.asarray(self.data, dtype=np.float64).ravel()
        valid = np.isfinite(values)
        if self.nodata is not None and np.isfinite(self.nodata):
            valid &= values != self.nodata
        return values[valid]

    def metadata(self) -> dict:
        values = self.valid_values()
        path_text = str(self.path)
        return {
            "path": None if path_text.startswith("<") else path_text,
            "height_datum": self.height_datum,
            "nodata": self.nodata, "valid_count": int(values.size),
            "min_m": float(np.min(values)), "max_m": float(np.max(values)),
            "window": {"xoff": self.xoff, "yoff": self.yoff, "width": self.width, "height": self.height},
        }


def _edge_points(window: PixelWindow, samples: int = 13) -> np.ndarray:
    xs = np.linspace(0, window.width - 1, samples)
    ys = np.linspace(0, window.height - 1, samples)
    return np.column_stack((
        np.concatenate((xs, xs, np.zeros_like(ys), np.full_like(ys, window.width - 1))),
        np.concatenate((np.zeros_like(xs), np.full_like(xs, window.height - 1), ys, ys)),
    ))


def read_dem_block(
    path: str | Path,
    left_rpc,
    left_window: PixelWindow,
    *,
    rpc_is_local: bool,
    margin_px: int = 64,
    height_datum: str = "ellipsoid",
) -> DEMBlock:
    path = Path(path).resolve()
    points = left_window.local_to_rpc(_edge_points(left_window), rpc_is_local=rpc_is_local)
    heights = np.full(len(points), float(left_rpc.height_off))
    lon, lat, status = rpcfast.localize(left_rpc, points[:, 0], points[:, 1], heights)
    lon, lat = np.asarray(lon), np.asarray(lat)
    valid = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
    if np.count_nonzero(valid) < 4:
        raise RuntimeError("left RPC footprint cannot be localized")
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(path)
    projection = dataset.GetProjection()
    transform = None
    if projection:
        target = _traditional(osr.SpatialReference(wkt=projection))
        source = _traditional(osr.SpatialReference())
        source.ImportFromEPSG(4326)
        if not source.IsSame(target):
            transform = osr.CoordinateTransformation(source, target)
    band = dataset.GetRasterBand(1)
    shell = DEMBlock(path, tuple(dataset.GetGeoTransform()), band.GetNoDataValue(), 0, 0,
                     np.empty((1, 1), np.float32), transform, height_datum)
    px, py = shell.geo_to_pixel(lon[valid], lat[valid])
    finite = np.isfinite(px) & np.isfinite(py)
    if np.count_nonzero(finite) < 4:
        raise RuntimeError("left footprint does not transform into DEM coordinates")
    x0 = max(0, int(math.floor(float(np.min(px[finite])))) - margin_px)
    y0 = max(0, int(math.floor(float(np.min(py[finite])))) - margin_px)
    x1 = min(dataset.RasterXSize, int(math.ceil(float(np.max(px[finite])))) + margin_px + 2)
    y1 = min(dataset.RasterYSize, int(math.ceil(float(np.max(py[finite])))) + margin_px + 2)
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("left footprint does not overlap DEM")
    data = np.asarray(band.ReadAsArray(x0, y0, x1 - x0, y1 - y0))
    result = DEMBlock(path, shell.geotransform, shell.nodata, x0, y0, data, transform, height_datum)
    if result.valid_values().size == 0:
        raise RuntimeError("DEM footprint block has no valid height")
    return result


def rpc_mean_height_dem(
    left_rpc,
    left_window: PixelWindow,
    *,
    rpc_is_local: bool,
    height_m: float,
    margin_fraction: float = 0.15,
    grid_size: int = 33,
) -> DEMBlock:
    """Build an in-memory constant ellipsoidal-height DEM from RPC offsets.

    This is the explicit no-DEM fallback.  It is intentionally a small
    georeferenced DEMBlock rather than a temporary raster file, so the
    rectifier remains self-contained and the model records the assumption.
    """

    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    points = left_window.local_to_rpc(_edge_points(left_window), rpc_is_local=rpc_is_local)
    heights = np.full(len(points), float(left_rpc.height_off), dtype=np.float64)
    lon, lat, status = rpcfast.localize(left_rpc, points[:, 0], points[:, 1], heights)
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    valid = localization_ok(status) & np.isfinite(lon) & np.isfinite(lat)
    if np.count_nonzero(valid) < 4:
        raise RuntimeError("left RPC footprint cannot be localized for mean-height fallback")

    lon_values, lat_values = lon[valid], lat[valid]
    lon_span = max(float(np.ptp(lon_values)), 1e-6)
    lat_span = max(float(np.ptp(lat_values)), 1e-6)
    lon_pad = lon_span * max(float(margin_fraction), 0.0) + 1e-6
    lat_pad = lat_span * max(float(margin_fraction), 0.0) + 1e-6
    lon_min, lon_max = float(np.min(lon_values) - lon_pad), float(np.max(lon_values) + lon_pad)
    lat_min, lat_max = float(np.min(lat_values) - lat_pad), float(np.max(lat_values) + lat_pad)
    data = np.full((grid_size, grid_size), float(height_m), dtype=np.float32)
    geotransform = (
        lon_min,
        (lon_max - lon_min) / (grid_size - 1),
        0.0,
        lat_max,
        0.0,
        -(lat_max - lat_min) / (grid_size - 1),
    )
    return DEMBlock(
        Path(f"<rpc_mean_height:{float(height_m):.6f}m>"),
        geotransform,
        None,
        0,
        0,
        data,
        None,
        "ellipsoid",
    )


def intersect_dem(
    rpc,
    dem: DEMBlock,
    rpc_xy,
    *,
    max_iterations: int = 8,
    tolerance_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(rpc_xy, dtype=np.float64)
    height = np.full(len(points), float(rpc.height_off), dtype=np.float64)
    status_text = np.full(len(points), "max_iter", dtype=object)
    active = np.ones(len(points), dtype=bool)
    lon = np.full(len(points), np.nan)
    lat = np.full(len(points), np.nan)
    for _ in range(max_iterations):
        ids = np.flatnonzero(active)
        if not ids.size:
            break
        lo, la, status = rpcfast.localize(rpc, points[ids, 0], points[ids, 1], height[ids])
        lo, la = np.asarray(lo), np.asarray(la)
        good = localization_ok(status) & np.isfinite(lo) & np.isfinite(la)
        lon[ids[good]], lat[ids[good]] = lo[good], la[good]
        bad_ids = ids[~good]
        status_text[bad_ids] = "rpc_failure"
        active[bad_ids] = False
        good_ids = ids[good]
        sampled = dem.sample(lo[good], la[good])
        fallback = ~np.isfinite(sampled)
        status_text[good_ids[fallback]] = "dem_nodata_fallback"
        active[good_ids[fallback]] = False
        converged = np.isfinite(sampled) & (np.abs(sampled - height[good_ids]) <= tolerance_m)
        status_text[good_ids[converged]] = "ok"
        active[good_ids[converged]] = False
        update = np.isfinite(sampled) & ~converged
        height[good_ids[update]] = sampled[update]
    return np.column_stack((lon, lat, height)), status_text
