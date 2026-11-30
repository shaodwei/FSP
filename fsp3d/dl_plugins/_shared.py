from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import torch


def import_common(vendor: Path):
    training = vendor / "us3d_training"
    sys.path.insert(0, str(training))
    return importlib.import_module("common")


def load_checkpoint(torch_module, path: Path):
    try:
        return torch_module.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch_module.load(path, map_location="cpu")


def standardize(array: np.ndarray, valid: np.ndarray, *, mean: float | None = None,
                std: float | None = None) -> np.ndarray:
    values = array[valid].astype(np.float64)
    if not values.size:
        raise ValueError("Image has no valid pixels")
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be supplied together")
    if mean is None:
        mean, std = float(values.mean()), float(values.std())
    else:
        mean, std = float(mean), float(std)
    if not np.isfinite(mean):
        raise ValueError("Image has a non-finite mean")
    if not np.isfinite(std) or std <= 1e-8:
        raise ValueError("Image has zero/non-finite standard deviation")
    result = np.zeros(array.shape, np.float32)
    result[valid] = ((array[valid].astype(np.float64) - mean) / std).astype(np.float32)
    return result


def percentile_uint8(array: np.ndarray, valid: np.ndarray, *, lo: float | None = None,
                     hi: float | None = None, invalid_fill: float = 0.0) -> np.ndarray:
    values = array[valid]
    if not values.size:
        raise ValueError("Image has no valid pixels")
    if (lo is None) != (hi is None):
        raise ValueError("lo and hi must be supplied together")
    if lo is None:
        lo, hi = np.percentile(values, [1.0, 99.0])
    else:
        lo, hi = float(lo), float(hi)
    if not np.isfinite(hi) or hi <= lo:
        raise ValueError("Percentile limits must be finite and increasing")
    if not np.isfinite(invalid_fill):
        raise ValueError("invalid_fill must be finite")
    result = np.full(array.shape, float(invalid_fill), np.float32)
    result[valid] = np.clip((array[valid] - lo) * 255.0 / (hi - lo), 0, 255)
    return result


def crop_tensors(prepared, y0: int, y1: int, x0: int, x1: int):
    return tuple(item[..., y0:y1, x0:x1] for item in prepared)
