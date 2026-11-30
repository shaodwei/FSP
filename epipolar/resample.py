from __future__ import annotations

from pathlib import Path

import numpy as np
from osgeo import gdal

from ._deps import load_cv2
from .mapping import RectificationMapping

gdal.UseExceptions()


def dense_inverse_maps(
    mapping: RectificationMapping,
    side: str,
    *,
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    width, height = mapping.output_size
    map_x = np.empty((height, width), dtype=np.float32)
    map_y = np.empty_like(map_x)
    columns = np.arange(width, dtype=np.float64)
    for y0 in range(0, height, chunk_rows):
        y1 = min(height, y0 + chunk_rows)
        uu, vv = np.meshgrid(columns, np.arange(y0, y1, dtype=np.float64))
        source = mapping.rect_to_original(side, np.column_stack((uu.ravel(), vv.ravel())))
        map_x[y0:y1] = source[:, 0].reshape(y1 - y0, width).astype(np.float32)
        map_y[y0:y1] = source[:, 1].reshape(y1 - y0, width).astype(np.float32)
    return map_x, map_y


def _source_mask(dataset) -> np.ndarray:
    mask = np.full((dataset.RasterYSize, dataset.RasterXSize), 255, dtype=np.uint8)
    for index in range(1, dataset.RasterCount + 1):
        band_mask = dataset.GetRasterBand(index).GetMaskBand().ReadAsArray().astype(np.uint8)
        mask &= np.where(band_mask > 0, 255, 0).astype(np.uint8)
    return mask


def _create_tiff(path: Path, width: int, height: int, bands: int, dtype: int):
    result = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, bands, dtype,
        options=["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"],
    )
    if result is None:
        raise RuntimeError(f"cannot create {path}")
    return result


def _bilinear_domain(map_x, map_y, width: int, height: int) -> np.ndarray:
    # ceil() expresses that every bilinear-kernel source pixel must be in range.
    return (
        np.isfinite(map_x) & np.isfinite(map_y)
        & (np.floor(map_x) >= 0) & (np.ceil(map_x) <= width - 1)
        & (np.floor(map_y) >= 0) & (np.ceil(map_y) <= height - 1)
    )


def _internal_holes(mask: np.ndarray) -> int:
    valid = mask > 0
    count = 0
    for row in valid:
        ids = np.flatnonzero(row)
        if ids.size > 1:
            count += int(np.count_nonzero(~row[ids[0]: ids[-1] + 1]))
    return count


def write_rectified_side(
    source_path: str | Path,
    output_path: str | Path,
    mask_path: str | Path,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> dict:
    cv2 = load_cv2()
    source = gdal.Open(str(source_path), gdal.GA_ReadOnly)
    if source is None:
        raise FileNotFoundError(source_path)
    if map_x.shape != map_y.shape:
        raise ValueError("inverse maps must have the same shape")
    height, width = map_x.shape
    data_type = source.GetRasterBand(1).DataType
    if any(source.GetRasterBand(i).DataType != data_type for i in range(1, source.RasterCount + 1)):
        raise ValueError("GeoTIFF output cannot preserve mixed per-band GDAL data types")
    output_path, mask_path = Path(output_path), Path(mask_path)
    output = _create_tiff(output_path, width, height, source.RasterCount, data_type)
    safe_x = np.where(np.isfinite(map_x), map_x, -1).astype(np.float32)
    safe_y = np.where(np.isfinite(map_y), map_y, -1).astype(np.float32)
    domain = _bilinear_domain(map_x, map_y, source.RasterXSize, source.RasterYSize)
    warped_mask = cv2.remap(
        _source_mask(source), safe_x, safe_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    valid = domain & (warped_mask == 255)
    nodata_values = []
    for index in range(1, source.RasterCount + 1):
        source_band = source.GetRasterBand(index)
        nodata = source_band.GetNoDataValue()
        nodata_values.append(nodata)
        warped = cv2.remap(
            source_band.ReadAsArray(), safe_x, safe_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        fill_value = nodata if nodata is not None and np.isfinite(nodata) else 0
        warped[~valid] = fill_value
        target_band = output.GetRasterBand(index)
        target_band.WriteArray(warped)
        if nodata is not None:
            target_band.SetNoDataValue(nodata)
    output.FlushCache()
    output = None
    mask_ds = _create_tiff(mask_path, width, height, 1, gdal.GDT_Byte)
    mask_array = np.where(valid, 255, 0).astype(np.uint8)
    mask_ds.GetRasterBand(1).WriteArray(mask_array)
    mask_ds.GetRasterBand(1).SetNoDataValue(0)
    mask_ds.GetRasterBand(1).SetDescription("valid=255 invalid=0")
    mask_ds.FlushCache()
    mask_ds = None
    source_info = {
        "width": source.RasterXSize, "height": source.RasterYSize,
        "bands": source.RasterCount, "gdal_dtype": int(data_type),
        "gdal_dtype_name": gdal.GetDataTypeName(data_type), "nodata": nodata_values,
    }
    source = None
    check = gdal.Open(str(output_path), gdal.GA_ReadOnly)
    output_info = {
        "width": check.RasterXSize, "height": check.RasterYSize,
        "bands": check.RasterCount, "gdal_dtype": int(check.GetRasterBand(1).DataType),
        "gdal_dtype_name": gdal.GetDataTypeName(check.GetRasterBand(1).DataType),
    }
    check = None
    return {
        "source": source_info, "output": output_info,
        "dtype_and_band_preserved": source_info["bands"] == output_info["bands"] and source_info["gdal_dtype"] == output_info["gdal_dtype"],
        "valid_pixels": int(np.count_nonzero(valid)), "valid_ratio": float(np.mean(valid)),
        "finite_mapping_ratio": float(np.mean(np.isfinite(map_x) & np.isfinite(map_y))),
        "internal_mask_holes_scanline": _internal_holes(mask_array),
    }


def write_rectified_pair(
    left_source: str | Path,
    right_source: str | Path,
    output_dir: str | Path,
    left_maps: tuple[np.ndarray, np.ndarray],
    right_maps: tuple[np.ndarray, np.ndarray],
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    left = write_rectified_side(left_source, output_dir / "left_rect.tif", output_dir / "left_valid_mask.tif", *left_maps)
    right = write_rectified_side(right_source, output_dir / "right_rect.tif", output_dir / "right_valid_mask.tif", *right_maps)
    return {"left": left, "right": right, "status": "pass" if left["dtype_and_band_preserved"] and right["dtype_and_band_preserved"] else "reject"}

