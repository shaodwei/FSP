"""High-precision, pixel-center-aligned image and RPC downsampling."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
import rpcfast

ALGORITHM = "area_float64_pixel_center_v1"
PROJECTION_TOLERANCE_PX = 1.0e-10


def _fingerprint(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rpc_tags(rpc) -> dict[str, str]:
    scalar_names = (
        "line_off", "samp_off", "lat_off", "long_off", "height_off",
        "line_scale", "samp_scale", "lat_scale", "long_scale", "height_scale",
    )
    tags = {name.upper(): format(float(getattr(rpc, name)), ".17g")
            for name in scalar_names}
    for name in ("line_num_coeff", "line_den_coeff", "samp_num_coeff", "samp_den_coeff"):
        tags[name.upper()] = " ".join(format(float(value), ".17g")
                                      for value in getattr(rpc, name))
    return tags


def scaled_rpc(rpc, *, scale_x: float, scale_y: float):
    """Return an RPC model matching a center-aligned raster resize.

    Raster resizing maps a destination center ``u`` to source coordinate
    ``(u + 0.5) * scale - 0.5``.  Applying the exact inverse to the RPC output
    preserves the ground-to-image mapping without refitting coefficients.
    """
    if not scale_x > 0 or not scale_y > 0:
        raise ValueError("realized RPC scale factors must be positive")
    return replace(
        rpc,
        samp_off=(rpc.samp_off + 0.5) / scale_x - 0.5,
        line_off=(rpc.line_off + 0.5) / scale_y - 0.5,
        samp_scale=rpc.samp_scale / scale_x,
        line_scale=rpc.line_scale / scale_y,
        source_path=None,
    )


def _projection_check(source_rpc, target_rpc, scale_x: float, scale_y: float) -> dict:
    levels = (-0.75, 0.0, 0.75)
    lon, lat, height = np.meshgrid(
        source_rpc.long_off + source_rpc.long_scale * np.asarray(levels),
        source_rpc.lat_off + source_rpc.lat_scale * np.asarray(levels),
        source_rpc.height_off + source_rpc.height_scale * np.asarray(levels),
        indexing="ij",
    )
    source_x, source_y = rpcfast.project(source_rpc, lon.ravel(), lat.ravel(), height.ravel())
    target_x, target_y = rpcfast.project(target_rpc, lon.ravel(), lat.ravel(), height.ravel())
    expected_x = (np.asarray(source_x) + 0.5) / scale_x - 0.5
    expected_y = (np.asarray(source_y) + 0.5) / scale_y - 0.5
    x_error = np.abs(np.asarray(target_x) - expected_x)
    y_error = np.abs(np.asarray(target_y) - expected_y)
    maximum = float(max(np.max(x_error), np.max(y_error)))
    return {
        "status": "pass" if maximum <= PROJECTION_TOLERANCE_PX else "failed",
        "sample_count": int(expected_x.size),
        "maximum_absolute_error_px": maximum,
        "tolerance_px": PROJECTION_TOLERANCE_PX,
    }


@dataclass(frozen=True)
class SamplingResult:
    image: Path
    rpc: Path
    manifest: Path
    report: dict
    reused: bool


def downsample_image_rpc(*, image: Path, rpc: Path, output_root: Path,
                         source_resolution_m: float, target_resolution_m: float,
                         reuse: bool = True) -> SamplingResult:
    """Downsample one explicit image/RPC pair and validate projection equivalence."""
    image = image.resolve()
    rpc = rpc.resolve()
    if not image.is_file() or not rpc.is_file():
        raise FileNotFoundError(f"sampling input is missing: {image} / {rpc}")
    nominal_scale = float(target_resolution_m) / float(source_resolution_m)
    if nominal_scale <= 1.0:
        raise ValueError("downsample_image_rpc requires target resolution > source resolution")

    source_hashes = {"image_sha256": _fingerprint(image), "rpc_sha256": _fingerprint(rpc)}
    identity = {
        "algorithm": ALGORITHM, **source_hashes,
        "source_resolution_m": float(source_resolution_m),
        "target_resolution_m": float(target_resolution_m),
    }
    digest = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    directory = output_root.resolve() / f"i_{digest}"
    output_image = directory / f"{image.stem}.tif"
    output_rpc = directory / f"{rpc.stem}.txt"
    manifest = directory / "sampling.json"

    if reuse and manifest.is_file() and output_image.is_file() and output_rpc.is_file():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        outputs = report.get("outputs", {})
        if (report.get("status") == "pass" and report.get("identity") == identity
                and outputs.get("image_sha256") == _fingerprint(output_image)
                and outputs.get("rpc_sha256") == _fingerprint(output_rpc)):
            return SamplingResult(output_image, output_rpc, manifest, report, True)

    source_model = rpcfast.read_rpc(rpc)
    directory.mkdir(parents=True, exist_ok=True)
    with rasterio.open(image) as source:
        source_width, source_height = source.width, source.height
        width = max(1, int(round(source.width / nominal_scale)))
        height = max(1, int(round(source.height / nominal_scale)))
        scale_x = source.width / width
        scale_y = source.height / height
        target_model = scaled_rpc(source_model, scale_x=scale_x, scale_y=scale_y)

        values = source.read(
            out_shape=(source.count, height, width),
            out_dtype="float64",
            resampling=Resampling.average,
        )
        profile = source.profile.copy()
        profile.update(
            driver="GTiff", width=width, height=height, dtype="float64",
            transform=source.transform * Affine.scale(scale_x, scale_y),
            compress="deflate", predictor=3, BIGTIFF="IF_SAFER",
        )
        default_tags = source.tags()
        band_tags = [source.tags(index) for index in range(1, source.count + 1)]

    with tempfile.TemporaryDirectory(prefix="fsp3d_sampling_", dir=directory) as temporary:
        temporary_root = Path(temporary)
        temporary_image = temporary_root / output_image.name
        temporary_rpc = temporary_root / output_rpc.name
        with rasterio.open(temporary_image, "w", **profile) as target:
            target.write(values)
            if default_tags:
                target.update_tags(**default_tags)
            target.update_tags(ns="RPC", **_rpc_tags(target_model))
            for index, tags in enumerate(band_tags, start=1):
                if tags:
                    target.update_tags(index, **tags)
        rpcfast.write_rpc(target_model, temporary_rpc)
        shutil.move(str(temporary_image), output_image)
        shutil.move(str(temporary_rpc), output_rpc)

    written_model = rpcfast.read_rpc(output_rpc)
    projection = _projection_check(source_model, written_model, scale_x, scale_y)
    if projection["status"] != "pass":
        raise RuntimeError(
            "scaled RPC failed projection-equivalence check: "
            f"{projection['maximum_absolute_error_px']} px")
    with rasterio.open(output_image) as target:
        embedded = target.tags(ns="RPC")
        shape_check = target.width == width and target.height == height
        dtype_check = target.dtypes == tuple("float64" for _ in range(target.count))
        embedded_samp_off = float(embedded.get("SAMP_OFF", "nan").split()[0])
        embedded_check = bool(embedded) and abs(embedded_samp_off - written_model.samp_off) < 1e-12
    checks = {
        "shape": "pass" if shape_check else "failed",
        "dtype_float64": "pass" if dtype_check else "failed",
        "embedded_rpc": "pass" if embedded_check else "failed",
        "projection_equivalence": projection,
    }
    if not shape_check or not dtype_check or not embedded_check:
        raise RuntimeError(f"sampled image integrity check failed: {checks}")

    report = {
        "status": "pass",
        "identity": identity,
        "inputs": {"image": str(image), "rpc": str(rpc), **source_hashes},
        "parameters": {
            "resampling": "average", "output_dtype": "float64",
            "pixel_mapping": "source=(target+0.5)*scale-0.5",
            "source_resolution_m": float(source_resolution_m),
            "requested_target_resolution_m": float(target_resolution_m),
            "nominal_scale": nominal_scale,
            "realized_scale_x": scale_x, "realized_scale_y": scale_y,
            "realized_resolution_x_m": float(source_resolution_m) * scale_x,
            "realized_resolution_y_m": float(source_resolution_m) * scale_y,
        },
        "shape": {"source": [source_height, source_width],
                  "target": [height, width]},
        "checks": checks,
        "outputs": {
            "image": str(output_image), "rpc": str(output_rpc),
            "image_sha256": _fingerprint(output_image),
            "rpc_sha256": _fingerprint(output_rpc),
        },
    }
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return SamplingResult(output_image, output_rpc, manifest, report, False)
