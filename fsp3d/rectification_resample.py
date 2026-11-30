"""Size-safe execution adapter for the authoritative RPC rectifier.

OpenCV's ``remap`` rejects either source or destination dimensions greater than
or equal to ``SHRT_MAX``.  WorldView strips can cross that limit even though the
validated rectifier's reverse maps and interpolation policy remain applicable.
This adapter keeps the reference mapping, masks, bilinear interpolation, output
dtype, and acceptance report, but executes the same remap over bounded windows.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np


OPENCV_REMAP_LIMIT = 32767
OUTPUT_BLOCK_COLUMNS = 4096
OUTPUT_BLOCK_ROWS = 256
_INSTALL_LOCK = threading.Lock()


def _source_mask_window(dataset, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    mask = np.full((height, width), 255, dtype=np.uint8)
    for index in range(1, dataset.RasterCount + 1):
        band_mask = dataset.GetRasterBand(index).GetMaskBand().ReadAsArray(
            x0, y0, width, height
        ).astype(np.uint8)
        mask &= np.where(band_mask > 0, 255, 0).astype(np.uint8)
    return mask


def _source_window(map_x: np.ndarray, map_y: np.ndarray, domain: np.ndarray) -> tuple[int, int, int, int] | None:
    if not np.any(domain):
        return None
    valid_x = map_x[domain]
    valid_y = map_y[domain]
    x0 = int(np.floor(np.min(valid_x)))
    y0 = int(np.floor(np.min(valid_y)))
    x1 = int(np.ceil(np.max(valid_x))) + 1
    y1 = int(np.ceil(np.max(valid_y))) + 1
    width, height = x1 - x0, y1 - y0
    if width >= OPENCV_REMAP_LIMIT or height >= OPENCV_REMAP_LIMIT:
        raise RuntimeError(
            "bounded rectification tile still exceeds OpenCV remap's SHRT_MAX limit: "
            f"source window={width}x{height}"
        )
    return x0, y0, width, height


def _write_rectified_side_blockwise(
    source_path: str | Path,
    output_path: str | Path,
    mask_path: str | Path,
    map_x: np.ndarray,
    map_y: np.ndarray,
    *,
    reference_globals: dict,
) -> dict:
    """Run the reference reverse resampler over bounded source/output windows."""
    cv2 = reference_globals["load_cv2"]()
    gdal = reference_globals["gdal"]
    create_tiff = reference_globals["_create_tiff"]
    bilinear_domain = reference_globals["_bilinear_domain"]
    internal_holes = reference_globals["_internal_holes"]

    source = gdal.Open(str(source_path), gdal.GA_ReadOnly)
    if source is None:
        raise FileNotFoundError(source_path)
    if map_x.shape != map_y.shape:
        raise ValueError("inverse maps must have the same shape")
    height, width = map_x.shape
    data_type = source.GetRasterBand(1).DataType
    if any(source.GetRasterBand(i).DataType != data_type
           for i in range(1, source.RasterCount + 1)):
        raise ValueError("GeoTIFF output cannot preserve mixed per-band GDAL data types")

    output_path, mask_path = Path(output_path), Path(mask_path)
    output = create_tiff(output_path, width, height, source.RasterCount, data_type)
    mask_ds = create_tiff(mask_path, width, height, 1, gdal.GDT_Byte)
    mask_band = mask_ds.GetRasterBand(1)
    mask_band.SetNoDataValue(0)
    mask_band.SetDescription("valid=255 invalid=0")
    nodata_values = [source.GetRasterBand(index).GetNoDataValue()
                     for index in range(1, source.RasterCount + 1)]
    for index, nodata in enumerate(nodata_values, 1):
        if nodata is not None:
            output.GetRasterBand(index).SetNoDataValue(nodata)

    valid_pixels = 0
    finite_mapping_pixels = 0
    hole_count = 0
    for out_y0 in range(0, height, OUTPUT_BLOCK_ROWS):
        out_y1 = min(height, out_y0 + OUTPUT_BLOCK_ROWS)
        slab_valid = np.zeros((out_y1 - out_y0, width), dtype=bool)
        for out_x0 in range(0, width, OUTPUT_BLOCK_COLUMNS):
            out_x1 = min(width, out_x0 + OUTPUT_BLOCK_COLUMNS)
            absolute_x = np.asarray(map_x[out_y0:out_y1, out_x0:out_x1], dtype=np.float32)
            absolute_y = np.asarray(map_y[out_y0:out_y1, out_x0:out_x1], dtype=np.float32)
            finite_mapping_pixels += int(np.count_nonzero(
                np.isfinite(absolute_x) & np.isfinite(absolute_y)
            ))
            domain = bilinear_domain(
                absolute_x, absolute_y, source.RasterXSize, source.RasterYSize
            )
            source_window = _source_window(absolute_x, absolute_y, domain)
            block_shape = absolute_x.shape
            if source_window is None:
                valid = np.zeros(block_shape, dtype=bool)
                for index, nodata in enumerate(nodata_values, 1):
                    fill_value = nodata if nodata is not None and np.isfinite(nodata) else 0
                    warped = np.full(block_shape, fill_value,
                                     dtype=source.GetRasterBand(index).ReadAsArray(0, 0, 1, 1).dtype)
                    output.GetRasterBand(index).WriteArray(warped, out_x0, out_y0)
            else:
                source_x0, source_y0, source_width, source_height = source_window
                safe_x = np.where(np.isfinite(absolute_x), absolute_x, -1).astype(np.float32)
                safe_y = np.where(np.isfinite(absolute_y), absolute_y, -1).astype(np.float32)
                local_x = safe_x - np.float32(source_x0)
                local_y = safe_y - np.float32(source_y0)
                warped_mask = cv2.remap(
                    _source_mask_window(
                        source, source_x0, source_y0, source_width, source_height
                    ),
                    local_x, local_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                valid = domain & (warped_mask == 255)
                for index, nodata in enumerate(nodata_values, 1):
                    source_data = source.GetRasterBand(index).ReadAsArray(
                        source_x0, source_y0, source_width, source_height
                    )
                    warped = cv2.remap(
                        source_data, local_x, local_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                    )
                    fill_value = nodata if nodata is not None and np.isfinite(nodata) else 0
                    warped[~valid] = fill_value
                    output.GetRasterBand(index).WriteArray(warped, out_x0, out_y0)
            slab_valid[:, out_x0:out_x1] = valid

        mask_array = np.where(slab_valid, 255, 0).astype(np.uint8)
        mask_band.WriteArray(mask_array, 0, out_y0)
        valid_pixels += int(np.count_nonzero(slab_valid))
        hole_count += int(internal_holes(mask_array))

    output.FlushCache()
    output = None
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
    pixel_count = max(1, width * height)
    return {
        "source": source_info, "output": output_info,
        "dtype_and_band_preserved": (
            source_info["bands"] == output_info["bands"]
            and source_info["gdal_dtype"] == output_info["gdal_dtype"]
        ),
        "valid_pixels": valid_pixels,
        "valid_ratio": float(valid_pixels / pixel_count),
        "finite_mapping_ratio": float(finite_mapping_pixels / pixel_count),
        "internal_mask_holes_scanline": hole_count,
        "opencv_remap_mode": "bounded_source_and_output_windows",
        "output_block_size": [OUTPUT_BLOCK_COLUMNS, OUTPUT_BLOCK_ROWS],
    }


def _write_rectified_pair_blockwise(
    left_source: str | Path,
    right_source: str | Path,
    output_dir: str | Path,
    left_maps: tuple[np.ndarray, np.ndarray],
    right_maps: tuple[np.ndarray, np.ndarray],
    *,
    reference_globals: dict,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    left = _write_rectified_side_blockwise(
        left_source, output_dir / "left_rect.tif", output_dir / "left_valid_mask.tif",
        *left_maps, reference_globals=reference_globals,
    )
    right = _write_rectified_side_blockwise(
        right_source, output_dir / "right_rect.tif", output_dir / "right_valid_mask.tif",
        *right_maps, reference_globals=reference_globals,
    )
    return {
        "left": left,
        "right": right,
        "status": "pass" if left["dtype_and_band_preserved"]
        and right["dtype_and_band_preserved"] else "reject",
        "opencv_remap_mode": "bounded_source_and_output_windows",
    }


def install_large_raster_resample(rectifier_module) -> None:
    """Install an idempotent size-dispatch around the reference pair writer."""
    with _INSTALL_LOCK:
        pipeline_globals = rectifier_module.rectify_pair.__globals__
        current = pipeline_globals["write_rectified_pair"]
        if getattr(current, "_fsp3d_large_raster_dispatch", False):
            return
        reference_globals = current.__globals__
        gdal = reference_globals["gdal"]

        def dispatch(left_source, right_source, output_dir, left_maps, right_maps):
            left_ds = gdal.Open(str(left_source), gdal.GA_ReadOnly)
            right_ds = gdal.Open(str(right_source), gdal.GA_ReadOnly)
            if left_ds is None:
                raise FileNotFoundError(left_source)
            if right_ds is None:
                raise FileNotFoundError(right_source)
            dimensions = (
                left_ds.RasterXSize, left_ds.RasterYSize,
                right_ds.RasterXSize, right_ds.RasterYSize,
                left_maps[0].shape[1], left_maps[0].shape[0],
                right_maps[0].shape[1], right_maps[0].shape[0],
            )
            left_ds = right_ds = None
            if max(dimensions) < OPENCV_REMAP_LIMIT:
                return current(left_source, right_source, output_dir, left_maps, right_maps)
            return _write_rectified_pair_blockwise(
                left_source, right_source, output_dir, left_maps, right_maps,
                reference_globals=reference_globals,
            )

        dispatch._fsp3d_large_raster_dispatch = True
        dispatch._fsp3d_original = current
        pipeline_globals["write_rectified_pair"] = dispatch
