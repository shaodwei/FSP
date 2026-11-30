from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
import numpy as np


def _symmetric_limit(values: np.ndarray, mask: np.ndarray) -> float:
    samples = np.abs(values[mask & np.isfinite(values)])
    return max(float(np.percentile(samples, 98)), 1e-6) if samples.size else 1.0


def plot_overview(
    *,
    chm: np.ndarray,
    difference: np.ndarray,
    vegetation: np.ndarray,
    interior: np.ndarray,
    eligible_reference: np.ndarray,
    overlap: np.ndarray,
    retained: np.ndarray,
    completeness_mask: np.ndarray,
    vegetation_threshold_m: float,
    completeness_threshold_m: float,
    gross_filter: dict[str, Any],
    output_path: Path,
    dpi: int,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    limit = _symmetric_limit(difference, overlap)
    normalization = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    filtered_difference = np.where(retained, difference, np.nan)

    classes = np.zeros(chm.shape, dtype=np.uint8)
    classes[eligible_reference] = 1
    classes[overlap] = 2
    classes[retained] = 3
    classes[completeness_mask] = 4
    class_cmap = ListedColormap(["#d9d9d9", "#fdae61", "#8073ac", "#2c7bb6", "#1a9641"])
    class_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), class_cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2), constrained_layout=True)
    image = axes[0, 0].imshow(np.where(interior, chm, np.nan), cmap="viridis")
    axes[0, 0].contour(vegetation, levels=[0.5], colors="white", linewidths=0.35)
    axes[0, 0].set_title(f"CHM and vegetation boundary ({vegetation_threshold_m:g} m)")
    fig.colorbar(image, ax=axes[0, 0], label="CHM (m)", shrink=0.82)

    raw_image = axes[0, 1].imshow(np.where(overlap, difference, np.nan), cmap="RdBu_r", norm=normalization)
    axes[0, 1].set_title("Difference before gross-error filtering")
    fig.colorbar(raw_image, ax=axes[0, 1], label="Generated − reference (m)", shrink=0.82)

    filtered_image = axes[0, 2].imshow(filtered_difference, cmap="RdBu_r", norm=normalization)
    axes[0, 2].set_title("Difference retained for accuracy statistics")
    fig.colorbar(filtered_image, ax=axes[0, 2], label="Generated − reference (m)", shrink=0.82)

    axes[1, 0].imshow(classes, cmap=class_cmap, norm=class_norm)
    axes[1, 0].set_title("Evaluation mask progression")
    legend_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=color, markeredgecolor="none", markersize=8, label=label)
        for color, label in zip(
            class_cmap.colors,
            ["excluded", "reference vegetation", "valid overlap", "retained", "|error| < completeness threshold"],
        )
    ]
    axes[1, 0].legend(handles=legend_handles, loc="lower left", fontsize=8, framealpha=0.88)

    retained_errors = difference[retained]
    axes[1, 1].hist(retained_errors, bins=70, color="#4477aa", alpha=0.82)
    axes[1, 1].axvline(0, color="black", linewidth=0.8)
    axes[1, 1].axvline(gross_filter["prefilter_signed_median_m"], color="#cc3311", linewidth=1.0, label="initial median")
    axes[1, 1].set_title("Retained signed-error distribution")
    axes[1, 1].set_xlabel("Generated − reference (m)")
    axes[1, 1].set_ylabel("Pixel count")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.2)

    absolute = np.sort(np.abs(retained_errors))
    cumulative = np.arange(1, absolute.size + 1) / absolute.size
    axes[1, 2].plot(absolute, cumulative, color="#228833", linewidth=1.4)
    axes[1, 2].axvline(completeness_threshold_m, color="#cc3311", linewidth=1.0, linestyle="--")
    axes[1, 2].set_xlim(left=0)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].set_title("Absolute-error cumulative distribution")
    axes[1, 2].set_xlabel("Absolute error (m)")
    axes[1, 2].set_ylabel("Retained fraction")
    axes[1, 2].grid(alpha=0.2)

    for axis in axes.flat[:4]:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_height_metrics(rows: list[dict[str, Any]], output_path: Path, dpi: int) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [row["height_label"] for row in rows]
    x = np.arange(len(rows))

    def values(name: str) -> np.ndarray:
        return np.array([np.nan if row.get(name) is None else row[name] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)
    axes[0].plot(x, values("rmse_m"), marker="o", label="RMSE")
    axes[0].plot(x, values("mae_m"), marker="s", label="MAE")
    axes[0].plot(x, values("signed_mean_m"), marker="^", label="Mean bias")
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_ylabel("Error (m)")
    axes[0].set_title("Accuracy by reference vegetation height")
    axes[0].legend(fontsize=8)

    axes[1].plot(x, values("coverage"), marker="o", label="valid overlap / reference")
    axes[1].plot(x, values("completeness_abs_error_lt_threshold"), marker="s", label="complete / reference")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Fraction")
    axes[1].set_title("Coverage and completeness")
    axes[1].legend(fontsize=8)

    axes[2].bar(x, values("reference_vegetation_count"), color="#bbbbbb", label="reference vegetation")
    axes[2].bar(x, values("retained_count_post_filter"), color="#4477aa", label="retained")
    axes[2].set_ylabel("Pixel count")
    axes[2].set_title("Available samples")
    axes[2].legend(fontsize=8)

    for axis in axes:
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_xlabel("CHM interval (m)")
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path
