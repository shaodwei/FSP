from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RectificationConfig:
    curve_step_px: int = 100
    along_curve_sample_step_px: int = 100
    center_height_samples: int = 11
    curve_height_samples: int = 7
    height_margin_m: float = 80.0
    output_padding_px: int = 4
    curve_degree: int = 2
    image_interpolation: str = "bilinear"
    mask_interpolation: str = "nearest"
    fit_max_abs_px: float = 0.20
    fit_p95_abs_px: float = 0.10
    roundtrip_p95_px: float = 0.05
    roundtrip_max_px: float = 0.20
    debug_grid_step_px: int = 100
    validation_step_px: int = 173
    edge_check_step_px: int = 32
    dem_margin_px: int = 64
    allow_rpc_mean_height_fallback: bool = True
    random_seed: int = 0
    def __post_init__(self) -> None:
        if self.curve_degree not in {1, 2}:
            raise ValueError("curve_degree must be 1 or 2")
        for name in (
            "curve_step_px",
            "along_curve_sample_step_px",
            "center_height_samples",
            "curve_height_samples",
            "edge_check_step_px",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
    def to_dict(self) -> dict:
        return asdict(self)
