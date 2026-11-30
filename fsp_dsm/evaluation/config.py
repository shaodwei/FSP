from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EdgeConfig:
    """Unreliable image-space border converted to a ground distance."""

    source_border_pixels: int = 84
    source_gsd_m: float = 0.5

    @property
    def distance_m(self) -> float:
        return self.source_border_pixels * self.source_gsd_m


@dataclass(frozen=True)
class GrossErrorConfig:
    """Median-centered initial-RMSE gross-error filter."""

    multiplier: float = 3.0


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration shared by one-scene and later batch evaluations."""

    vegetation_threshold_m: float = 2.0
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    gross_error: GrossErrorConfig = field(default_factory=GrossErrorConfig)
    completeness_threshold_m: float = 3.0
    accuracy_thresholds_m: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    height_bin_edges_m: tuple[float, ...] = (2.0, 5.0, 10.0, 15.0, 20.0, 30.0)
    dsm_resampling: str = "bilinear"
    difference_cache_dirname: str = "difference_cache"
    evaluation_dirname: str = "evaluations"
    save_evaluation_masks: bool = False
    make_plots: bool = False
    plot_dpi: int = 220

    def __post_init__(self) -> None:
        if self.vegetation_threshold_m < 0:
            raise ValueError("vegetation_threshold_m must be non-negative")
        if self.edge.source_border_pixels < 0 or self.edge.source_gsd_m <= 0:
            raise ValueError("edge pixel count must be non-negative and GSD must be positive")
        if self.gross_error.multiplier <= 0:
            raise ValueError("gross-error multiplier must be positive")
        if self.completeness_threshold_m <= 0:
            raise ValueError("completeness threshold must be positive")
        if not self.accuracy_thresholds_m or any(v <= 0 for v in self.accuracy_thresholds_m):
            raise ValueError("accuracy thresholds must contain positive values")
        if tuple(sorted(set(self.height_bin_edges_m))) != self.height_bin_edges_m:
            raise ValueError("height_bin_edges_m must be strictly increasing")
        if not self.height_bin_edges_m or self.height_bin_edges_m[0] != self.vegetation_threshold_m:
            raise ValueError("the first height-bin edge must equal vegetation_threshold_m")
        if self.dsm_resampling not in {"nearest", "bilinear", "cubic"}:
            raise ValueError("dsm_resampling must be nearest, bilinear, or cubic")
        if self.plot_dpi < 72:
            raise ValueError("plot_dpi must be at least 72")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["edge"]["distance_m"] = self.edge.distance_m
        result["filter_definition"] = (
            "retain error within initial median +/- multiplier * "
            "sqrt(mean((error - initial median)^2))"
        )
        return result
