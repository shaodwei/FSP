from __future__ import annotations

import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(__file__).rsplit("\\", 2)[0].rsplit("/", 2)[0])
from _shared import crop_tensors, load_checkpoint, standardize  # noqa: E402


class Adapter:
    min_disp, max_disp = -128.0, 128.0

    def __init__(self, spec):
        self.spec, self.device, self.model = spec, torch.device("cuda:0"), None

    def load(self):
        sys.path.insert(0, str(self.spec.root / "vendor"))
        from hmsm_pytorch import HMSMNet
        payload = load_checkpoint(torch, self.spec.checkpoint)
        metadata = payload.get("metadata", {})
        if not (metadata.get("from_scratch") and metadata.get("formal_run")):
            raise ValueError("Not the formal HMSM US3D scratch checkpoint")
        self.model = HMSMNet(image_channels=1, min_disp=-128, max_disp=128)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(self.device).eval()

    def prepare(self, left, right, left_valid, right_valid):
        left = standardize(left, left_valid); right = standardize(right, right_valid)
        kernel = np.asarray([[1.0, 0.0, -1.0]], np.float32)
        gx = cv2.filter2D(left, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
        gy = cv2.filter2D(left, cv2.CV_32F, kernel.T, borderType=cv2.BORDER_CONSTANT)
        return tuple(torch.from_numpy(np.ascontiguousarray(x))[None, None] for x in (left, right, gx, gy))

    crop_prepared = staticmethod(crop_tensors)

    @torch.inference_mode()
    def predict_prepared(self, prepared):
        inputs = [item.to(self.device) for item in prepared]
        height, width = inputs[0].shape[-2:]
        pad_height = (-height) % 64
        pad_width = (-width) % 64
        if pad_height or pad_width:
            inputs = [F.pad(item, (0, pad_width, 0, pad_height)) for item in inputs]
        with torch.autocast("cuda", dtype=torch.float16):
            output = self.model(*inputs)[-1]
        return output[0, 0, :height, :width].float().cpu().numpy()
