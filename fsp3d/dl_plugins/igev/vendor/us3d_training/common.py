"""Shared dataset, model, loss, checkpoint and metric helpers.

This fork changes IGEV's image stems to one channel and its geometry volume to
native signed disparity. US3D ``d = x_left - x_right`` is learned directly in
``[-128, 128)`` without image shifting or target offsets.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


HERE = Path(__file__).resolve().parent
METHOD_DIR = HERE.parent
UPSTREAM_DIR = METHOD_DIR / "upstream" / "IGEV-Stereo"
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from core.igev_stereo import IGEVStereo  # noqa: E402


MIN_DISP = -128.0
MAX_DISP = 128.0  # exclusive; source +128 pixels remain stored but are masked
NETWORK_MIN_DISP = -128
NETWORK_MAX_DISP = 128
INVALID_DISP = -999.0
IMAGE_SHAPE = (1024, 1024)


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        import yaml
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def set_reproducible(seed: int, deterministic: bool, tf32: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def read_manifest(root: Path, split: str, *, verify_files: bool = True) -> list[dict[str, Any]]:
    path = root / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"id", "split", "group", "city", "left", "right", "disp"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Invalid or empty manifest: {path}")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = row["id"]
        if row["split"] != split or sample_id in seen:
            raise ValueError(f"Split mismatch or duplicate id in {path}: {sample_id}")
        seen.add(sample_id)
        resolved: dict[str, Any] = dict(row)
        for key in ("left", "right", "disp"):
            candidate = (root / row[key]).resolve()
            if verify_files and not candidate.is_file():
                raise FileNotFoundError(candidate)
            resolved[key] = candidate
        result.append(resolved)
    return result


def read_gray16(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.dtype != np.uint16 or image.ndim != 2 or tuple(image.shape) != IMAGE_SHAPE:
        raise ValueError(f"Expected uint16 1024x1024 panchromatic TIFF, got {image.dtype} {image.shape}: {path}")
    return image


def read_disparity(path: Path) -> np.ndarray:
    disparity = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if disparity is None:
        raise FileNotFoundError(path)
    if disparity.dtype != np.float32 or disparity.ndim != 2 or tuple(disparity.shape) != IMAGE_SHAPE:
        raise ValueError(f"Expected float32 1024x1024 disparity TIFF, got {disparity.dtype} {disparity.shape}: {path}")
    return disparity


def percentile_uint8(image: np.ndarray, lower: float, upper: float) -> np.ndarray:
    values = image[np.isfinite(image)]
    if values.size == 0:
        raise ValueError("Image has no finite pixels")
    lo, hi = np.percentile(values, [lower, upper])
    if not math.isfinite(float(lo)) or not math.isfinite(float(hi)) or hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((image.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
    return scaled.astype(np.uint8)


def native_target_and_mask(disparity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = disparity.astype(np.float32).copy()
    valid = (
        np.isfinite(disparity)
        & (disparity != INVALID_DISP)
        & (disparity >= MIN_DISP)
        & (disparity < MAX_DISP)
    )
    x = np.arange(disparity.shape[1], dtype=np.float32)[None, :]
    match_x = x - target
    in_bounds = (match_x >= 0.0) & (match_x <= disparity.shape[1] - 1)
    valid &= in_bounds
    target[~valid] = 0.0
    return target, valid


def _radiometric(image: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    value = image.astype(np.float32) / 255.0
    gain = rng.uniform(1.0 - 0.08 * strength, 1.0 + 0.08 * strength)
    gamma = rng.uniform(1.0 - 0.06 * strength, 1.0 + 0.06 * strength)
    bias = rng.uniform(-0.02 * strength, 0.02 * strength)
    value = np.power(np.clip(value, 0.0, 1.0), gamma) * gain + bias
    return np.clip(value * 255.0, 0.0, 255.0).astype(np.uint8)


class US3DIGEV(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        *,
        crop_size: tuple[int, int] | None,
        lower_percentile: float = 1.0,
        upper_percentile: float = 99.0,
        augment_probability: float = 0.0,
        augment_strength: float = 1.0,
        seed: int = 20260813,
        epoch: int = 0,
        limit: int | None = None,
    ) -> None:
        self.root = root.resolve()
        self.split = split
        self.rows = read_manifest(self.root, split)
        if limit is not None and limit > 0:
            self.rows = self.rows[:limit]
        self.crop_size = crop_size
        self.lower_percentile = float(lower_percentile)
        self.upper_percentile = float(upper_percentile)
        self.augment_probability = float(augment_probability)
        self.augment_strength = float(augment_strength)
        self.seed = int(seed)
        self.epoch = int(epoch)
        if crop_size is not None:
            crop_h, crop_w = crop_size
            if crop_h % 32 or crop_w % 32 or crop_w <= max(abs(NETWORK_MIN_DISP), abs(NETWORK_MAX_DISP)):
                raise ValueError("Training crop must be divisible by 32 and wider than 128 pixels")
            if crop_h > IMAGE_SHAPE[0] or crop_w > IMAGE_SHAPE[1]:
                raise ValueError(f"Crop {crop_size} exceeds source image {IMAGE_SHAPE}")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        left_raw = read_gray16(row["left"])
        right_raw = read_gray16(row["right"])
        disparity = read_disparity(row["disp"])
        left = percentile_uint8(left_raw, self.lower_percentile, self.upper_percentile)
        right = percentile_uint8(right_raw, self.lower_percentile, self.upper_percentile)
        target, valid = native_target_and_mask(disparity)

        rng = np.random.default_rng(self.seed + self.epoch * 10_000_019 + index * 101)
        if self.crop_size is not None:
            crop_h, crop_w = self.crop_size
            y0 = int(rng.integers(0, IMAGE_SHAPE[0] - crop_h + 1))
            x0 = int(rng.integers(0, IMAGE_SHAPE[1] - crop_w + 1))
            region = np.s_[y0:y0 + crop_h, x0:x0 + crop_w]
            left, right, target, valid = left[region], right[region], target[region], valid[region]
            local_x = np.arange(crop_w, dtype=np.float32)[None, :]
            match_x = local_x - target
            valid &= (match_x >= 0.0) & (match_x <= crop_w - 1)

        augmented = self.split == "train" and rng.random() < self.augment_probability
        if augmented:
            left = _radiometric(left, rng, self.augment_strength)
            right = _radiometric(right, rng, self.augment_strength)

        return {
            "id": row["id"],
            "group": row["group"],
            "city": row["city"],
            "left": torch.from_numpy(np.ascontiguousarray(left))[None].float(),
            "right": torch.from_numpy(np.ascontiguousarray(right))[None].float(),
            "target": torch.from_numpy(np.ascontiguousarray(target))[None],
            "valid": torch.from_numpy(np.ascontiguousarray(valid)),
            "augmented": augmented,
        }


def model_args(config: dict[str, Any]) -> Namespace:
    model = config["model"]
    min_disp = int(model["min_disp"])
    max_disp = int(model["max_disp"])
    if min_disp != NETWORK_MIN_DISP or max_disp != NETWORK_MAX_DISP:
        raise ValueError("Native signed US3D training requires [-128,128)")
    if min_disp % 32 or max_disp % 32:
        raise ValueError("Signed disparity bounds must be divisible by 32")
    return Namespace(
        hidden_dims=[int(x) for x in model["hidden_dims"]],
        corr_levels=int(model["corr_levels"]),
        corr_radius=int(model["corr_radius"]),
        n_downsample=int(model["n_downsample"]),
        n_gru_layers=int(model["n_gru_layers"]),
        input_channels=int(model["input_channels"]),
        min_disp=min_disp,
        max_disp=max_disp,
        mixed_precision=bool(model["mixed_precision"]),
        precision_dtype=str(model["precision_dtype"]),
    )


def make_model(config: dict[str, Any]) -> IGEVStereo:
    return IGEVStereo(model_args(config))


def freeze_batch_norm(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)


def extract_model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint does not contain a state dict")
    result = {}
    for key, value in checkpoint.items():
        clean = key[7:] if key.startswith("module.") else key
        result[clean] = value
    return result


def sequence_loss(
    predictions: list[torch.Tensor],
    initial: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    gamma: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    mask = valid[:, None].bool() & torch.isfinite(target) & (target >= NETWORK_MIN_DISP) & (target < NETWORK_MAX_DISP)
    if not bool(mask.any()):
        raise RuntimeError("Batch has no valid disparity pixels after signed-range rebasing")
    count = len(predictions)
    if count < 1:
        raise ValueError("IGEV returned no recurrent predictions")
    loss = F.smooth_l1_loss(initial[mask], target[mask], reduction="mean")
    adjusted_gamma = gamma ** (15.0 / max(count - 1, 1))
    for index, prediction in enumerate(predictions):
        weight = adjusted_gamma ** (count - index - 1)
        loss = loss + weight * (prediction[mask] - target[mask]).abs().mean()
    error = (predictions[-1].detach() - target).abs()[mask]
    metrics = {
        "epe": float(error.mean()),
        "bad1": float((error > 1.0).float().mean()),
        "bad3": float((error > 3.0).float().mean()),
        "valid_pixels": float(mask.sum()),
    }
    return loss, metrics


def metric_sums(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    mask = valid[:, None].bool() & torch.isfinite(target)
    error = prediction.float() - target.float()
    values = error[mask]
    if values.numel() == 0:
        return torch.zeros(8, dtype=torch.float64, device=prediction.device)
    absolute = values.abs()
    return torch.stack(
        [
            absolute.sum(dtype=torch.float64),
            values.square().sum(dtype=torch.float64),
            values.sum(dtype=torch.float64),
            (absolute > 1.0).sum(dtype=torch.float64),
            (absolute > 2.0).sum(dtype=torch.float64),
            (absolute > 3.0).sum(dtype=torch.float64),
            torch.tensor(float(values.numel()), dtype=torch.float64, device=values.device),
            valid.sum(dtype=torch.float64),
        ]
    )


def metrics_from_sums(sums: torch.Tensor) -> dict[str, float]:
    values = sums.detach().cpu().double().numpy()
    count = max(float(values[6]), 1.0)
    return {
        "epe_px": float(values[0] / count),
        "rmse_px": float(math.sqrt(values[1] / count)),
        "bias_px": float(values[2] / count),
        "bad1_percent": float(100.0 * values[3] / count),
        "bad2_percent": float(100.0 * values[4] / count),
        "d1_gt_3px_percent": float(100.0 * values[5] / count),
        "valid_pixels": int(values[6]),
    }


def pad_to_32(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = tensor.shape[-2:]
    pad_h = (32 - height % 32) % 32
    pad_w = (32 - width % 32) % 32
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
    return tensor, (pad_h, pad_w)


@torch.inference_mode()
def predict(model: torch.nn.Module, left: torch.Tensor, right: torch.Tensor, iters: int) -> torch.Tensor:
    height, width = left.shape[-2:]
    left, _ = pad_to_32(left)
    right, _ = pad_to_32(right)
    output = model(left, right, iters=iters, test_mode=True)
    return output[..., :height, :width]
