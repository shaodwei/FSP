from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, str(__file__).rsplit("\\", 2)[0].rsplit("/", 2)[0])
from _shared import crop_tensors, import_common, load_checkpoint, standardize  # noqa: E402


class Adapter:
    min_disp, max_disp = -128.0, 128.0

    def __init__(self, spec):
        self.spec, self.device = spec, torch.device("cuda:0")

    def load(self):
        self.common = import_common(self.spec.root / "vendor")
        payload = load_checkpoint(torch, self.spec.checkpoint)
        if payload.get("initialization") != "random_scratch_single_band_signed_gmstereo":
            raise ValueError("Not a native signed GMStereo checkpoint")
        self.config = payload.get("config", self.common.load_config(self.spec.config))
        self.model = self.common.make_model(self.config).to(self.device)
        self.model.load_state_dict(self.common.extract_model_state(payload), strict=True)
        self.model.eval(); self.common.freeze_batch_norm(self.model)

    def prepare(self, left, right, left_valid, right_valid):
        left = standardize(left, left_valid); right = standardize(right, right_valid)
        return tuple(torch.from_numpy(np.ascontiguousarray(x))[None, None].float() for x in (left, right))

    crop_prepared = staticmethod(crop_tensors)

    @torch.inference_mode()
    def predict_prepared(self, prepared):
        left, right = (item.to(self.device) for item in prepared)
        output = self.common.predict(self.model, left, right, self.config)
        while output.ndim > 2:
            output = output[0]
        return output.float().cpu().numpy()
