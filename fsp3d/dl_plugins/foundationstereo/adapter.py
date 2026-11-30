from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import torch
from omegaconf import OmegaConf


def _temporary_rgb(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Make the model-only RGB array without changing FSP-3D radiometry."""
    selected = valid & np.isfinite(values)
    if not selected.any():
        raise ValueError("FoundationStereo input has no finite valid pixels")
    fill = float(np.median(values[selected]))
    mono = np.where(selected, values, fill).astype(np.float32, copy=False)
    mono = np.clip(mono, 0.0, 255.0)
    return np.repeat(mono[None, None], 3, axis=1)


class Adapter:
    # The selected official small checkpoint searches non-negative disparity
    # up to max_disp. FSP-3D applies the configured common interval after the
    # adapter converts its output convention.
    min_disp, max_disp = 0.0, 416.0

    def __init__(self, spec):
        self.spec = spec
        self.device = torch.device("cuda:0")
        self.model = None
        self.valid_iters = 16
        self.right_epipolar_shift_px = 0

    def load(self):
        os.environ.setdefault("XFORMERS_DISABLED", "1")
        source = Path(os.environ.get("FOUNDATIONSTEREO_ROOT", self.spec.root / "vendor" / "FoundationStereo"))
        if not source.is_dir():
            raise FileNotFoundError(
                f"FoundationStereo source not found at {source}. Clone https://github.com/NVlabs/FoundationStereo "
                "there or set FOUNDATIONSTEREO_ROOT."
            )
        sys.path.insert(0, str(source))
        # Utils.py imports Open3D for optional point-cloud visualization. The
        # matching adapter never calls those functions, so avoid adding a
        # several-hundred-MB visualization runtime to the production worker.
        sys.modules.setdefault("open3d", types.ModuleType("open3d"))
        from core.foundation_stereo import FoundationStereo

        deployment = json.loads(self.spec.config.read_text(encoding="utf-8"))
        cfg = OmegaConf.load(self.spec.root / deployment["official_config"])
        cfg["vit_size"] = deployment["vit_size"]
        cfg["mixed_precision"] = True
        cfg["low_memory"] = True
        self.valid_iters = int(deployment["valid_iters"])
        self.right_epipolar_shift_px = int(deployment.get("right_epipolar_shift_px", 0))
        self.min_disp = -float(self.right_epipolar_shift_px)
        self.max_disp = float(cfg.max_disp) - float(self.right_epipolar_shift_px)
        self.model = FoundationStereo(cfg)
        try:
            checkpoint = torch.load(
                self.spec.checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(self.spec.checkpoint, map_location="cpu")
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()

    def prepare(self, left, right, left_valid, right_valid):
        return (
            torch.from_numpy(np.ascontiguousarray(_temporary_rgb(left, left_valid))),
            torch.from_numpy(np.ascontiguousarray(_temporary_rgb(right, right_valid))),
        )

    @staticmethod
    def crop_prepared(prepared, y0: int, y1: int, x0: int, x1: int):
        return tuple(item[..., y0:y1, x0:x1] for item in prepared)

    @torch.inference_mode()
    def predict_prepared(self, prepared):
        from core.utils.utils import InputPadder

        left, right = (item.to(self.device, non_blocking=True) for item in prepared)
        height, width = left.shape[-2:]
        shift = self.right_epipolar_shift_px
        if shift > 0:
            shifted = torch.empty_like(right)
            shifted[..., :, :shift] = right[..., :, :1]
            shifted[..., :, shift:] = right[..., :, :-shift]
            right = shifted
        padder = InputPadder(left.shape, divis_by=32, force_square=False)
        left, right = padder.pad(left, right)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            disparity = self.model.forward(
                left, right, iters=self.valid_iters, test_mode=True,
                low_memory=True)
        disparity = padder.unpad(disparity.float())
        if shift > 0:
            disparity = disparity - float(shift)
        return disparity.detach().cpu().numpy().reshape(height, width)
