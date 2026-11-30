from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, str(__file__).rsplit("\\", 2)[0].rsplit("/", 2)[0])
from _shared import crop_tensors, import_common, load_checkpoint, percentile_uint8  # noqa: E402


class Adapter:
    min_disp, max_disp = -128.0, 128.0

    def __init__(self, spec):
        self.spec, self.device = spec, torch.device("cuda:0")
        self.preprocess_statistics = None
        self.invalid_fill = 0.0

    def configure_invalid_fill(self, value):
        value = float(value)
        if not np.isfinite(value) or not 0.0 <= value <= 255.0:
            raise ValueError("IGEV invalid fill must be finite and within [0, 255]")
        self.invalid_fill = value

    def configure_preprocessing(self, statistics):
        if statistics.get("mode") != "per_image_percentile_uint8":
            raise ValueError("IGEV requires per_image_percentile_uint8 statistics")
        for side in ("left", "right"):
            values = statistics.get(side, {})
            if set(values) != {"lo", "hi"}:
                raise ValueError(f"IGEV {side} statistics require exactly lo and hi")
            if not np.isfinite(values["lo"]) or not np.isfinite(values["hi"]) \
                    or float(values["hi"]) <= float(values["lo"]):
                raise ValueError(f"IGEV {side} statistics are invalid")
        self.preprocess_statistics = statistics

    def load(self):
        # The frozen IGEV implementation targets timm 0.5.4. Keep that pure-
        # Python compatibility dependency inside this isolated plugin instead
        # of downgrading FSP-3D's shared environment.
        sys.path.insert(0, str(self.spec.root / "runtime_deps"))
        self.common = import_common(self.spec.root / "vendor")
        payload = load_checkpoint(torch, self.spec.checkpoint)
        if payload.get("initialization") != "random_scratch_single_band_signed":
            raise ValueError("Not a native signed IGEV checkpoint")
        self.config = payload.get("config", self.common.load_config(self.spec.config))
        self.model = self.common.make_model(self.config).to(self.device)
        self.model.load_state_dict(self.common.extract_model_state(payload), strict=True)
        self.model.eval(); self.common.freeze_batch_norm(self.model)

    def prepare(self, left, right, left_valid, right_valid):
        if self.preprocess_statistics is None:
            left = percentile_uint8(left, left_valid, invalid_fill=self.invalid_fill)
            right = percentile_uint8(right, right_valid, invalid_fill=self.invalid_fill)
        else:
            left_stats = self.preprocess_statistics["left"]
            right_stats = self.preprocess_statistics["right"]
            left = percentile_uint8(
                left, left_valid, **left_stats, invalid_fill=self.invalid_fill)
            right = percentile_uint8(
                right, right_valid, **right_stats, invalid_fill=self.invalid_fill)
        return tuple(torch.from_numpy(np.ascontiguousarray(x))[None, None].float() for x in (left, right))

    crop_prepared = staticmethod(crop_tensors)

    @torch.inference_mode()
    def predict_prepared(self, prepared):
        left, right = (item.to(self.device) for item in prepared)
        output = self.common.predict(self.model, left, right, int(self.config["model"]["valid_iters"]))
        return output[0, 0].float().cpu().numpy()
