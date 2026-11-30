"""Configuration-specific Pareto selection and sequence-bootstrap stability.

Implements Section 2.4 and Supplement S2.C (Table S1) of the paper:
- Equal-weight min-max normalized RMSE and W3R regret across candidate settings
- Strict two-objective Pareto-front membership (minimize RMSE, maximize W3R)
- 2,000-resample solar-sequence bootstrap stability keeping pair orientations together
- Leave-one-sequence-out joint RMSE-W3R percentile comparator ranking (P5, P50, P95)
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


PAIR_CONVERGENCE_DEG: dict[str, int] = {
    "v00__vp10": 10,
    "vm10__v00": 10,
    "v00__vp20": 20,
    "vm20__v00": 20,
    "v00__vp30": 30,
    "vm30__v00": 30,
    "vm10__vp30": 40,
    "vm30__vp10": 40,
}


def min_max_regret(values: Iterable[float], *, lower_is_better: bool) -> np.ndarray:
    """Min-max normalize an objective vector into [0, 1] regret (0 = best)."""
    array = np.asarray(list(values), dtype=np.float64)
    finite = np.isfinite(array)
    result = np.full(array.shape, np.inf, dtype=np.float64)
    if not finite.any():
        return result
    lo = float(np.nanmin(array[finite]))
    hi = float(np.nanmax(array[finite]))
    if math.isclose(lo, hi, rel_tol=0.0, abs_tol=1e-12):
        result[finite] = 0.0
    elif lower_is_better:
        result[finite] = (array[finite] - lo) / (hi - lo)
    else:
        result[finite] = (hi - array[finite]) / (hi - lo)
    return result


def equal_weight_joint_loss(
    rmse_m: Iterable[float],
    w3r: Iterable[float],
    *,
    accuracy_weight: float = 0.5,
) -> np.ndarray:
    """Weighted average of min-max normalized RMSE regret and W3R regret."""
    if not 0.0 <= accuracy_weight <= 1.0:
        raise ValueError("accuracy_weight must lie in [0, 1]")
    rmse_regret = min_max_regret(rmse_m, lower_is_better=True)
    w3r_regret = min_max_regret(w3r, lower_is_better=False)
    return accuracy_weight * rmse_regret + (1.0 - accuracy_weight) * w3r_regret


def strict_pareto_mask(rmse_m: Iterable[float], w3r: Iterable[float]) -> np.ndarray:
    """Return boolean mask of non-dominated settings (lower RMSE and higher W3R)."""
    rmse = np.asarray(list(rmse_m), dtype=np.float64)
    completeness = np.asarray(list(w3r), dtype=np.float64)
    if rmse.shape != completeness.shape or rmse.ndim != 1:
        raise ValueError("rmse_m and w3r must be 1D arrays of equal length")
    n = rmse.size
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not (np.isfinite(rmse[i]) and np.isfinite(completeness[i])):
            is_pareto[i] = False
            continue
        dominated = (
            (rmse <= rmse[i])
            & (completeness >= completeness[i])
            & ((rmse < rmse[i]) | (completeness > completeness[i]))
        )
        if np.any(dominated):
            is_pareto[i] = False
    return is_pareto


def select_configuration_pareto(
    cases: pd.DataFrame,
    *,
    config_columns: Sequence[str] = ("config_id", "method", "window_level", "P1", "P2"),
    site_col: str = "site",
    angle_col: str = "convergence_angle_deg",
    seq_col: str = "seq",
    rmse_col: str = "rmse_m",
    w3r_col: str = "w3r_percent",
    n_bootstrap: int = 2000,
    seed: int = 20260817,
) -> pd.DataFrame:
    """Select optimal SGM settings per (forest, angle) stratum with sequence bootstrap.

    Within each (site, convergence_angle_deg) combination:
    1. Average RMSE and W3R across pair orientations within each solar sequence,
       then across all solar sequences.
    2. Compute equal-weight min-max normalized regret across candidate configurations.
    3. Resample solar sequences with replacement ``n_bootstrap`` times (retaining both
       pair orientations per sequence) and record the percentage of resamples in which
       each configuration achieves the lowest equal-weight loss.
    """
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    required = {site_col, angle_col, seq_col, rmse_col, w3r_col, *config_columns}
    missing = required - set(cases.columns)
    if missing:
        raise ValueError(f"cases DataFrame is missing required columns: {sorted(missing)}")

    summaries: list[pd.DataFrame] = []

    for (site, angle), stratum in cases.groupby([site_col, angle_col], sort=True, observed=True):
        rng = np.random.default_rng(seed)
        seq_means = (
            stratum.groupby([seq_col, *config_columns], dropna=False, observed=True)[[rmse_col, w3r_col]]
            .mean()
            .reset_index()
        )
        summary = (
            seq_means.groupby(list(config_columns), dropna=False, observed=True)
            .agg(
                rmse_m=(rmse_col, "mean"),
                w3r_percent=(w3r_col, "mean"),
                sequence_count=(seq_col, "nunique"),
            )
            .reset_index()
            .sort_values(config_columns[0])
            .reset_index(drop=True)
        )
        summary.insert(0, angle_col, angle)
        summary.insert(0, site_col, site)
        summary["strict_mean_pareto"] = strict_pareto_mask(
            summary["rmse_m"].to_numpy(), summary["w3r_percent"].to_numpy()
        )
        loss = equal_weight_joint_loss(
            summary["rmse_m"].to_numpy(), summary["w3r_percent"].to_numpy(), accuracy_weight=0.5
        )
        summary["equal_weight_loss"] = loss

        order = summary[config_columns[0]].tolist()
        rmse_mat = (
            seq_means.pivot(index=seq_col, columns=config_columns[0], values=rmse_col)
            .reindex(columns=order)
        )
        w3r_mat = (
            seq_means.pivot(index=seq_col, columns=config_columns[0], values=w3r_col)
            .reindex(index=rmse_mat.index, columns=order)
        )
        if rmse_mat.isna().any().any() or w3r_mat.isna().any().any():
            raise ValueError(f"{site}/{angle}: incomplete sequence x configuration matrix")

        rmse_arr = rmse_mat.to_numpy(dtype=np.float64)
        w3r_arr = w3r_mat.to_numpy(dtype=np.float64)
        win_counts = np.zeros(len(summary), dtype=np.int64)
        n_seq = rmse_arr.shape[0]
        for _ in range(n_bootstrap):
            sampled = rng.integers(0, n_seq, size=n_seq)
            boot_loss = equal_weight_joint_loss(
                rmse_arr[sampled].mean(axis=0),
                w3r_arr[sampled].mean(axis=0),
                accuracy_weight=0.5,
            )
            win_counts[int(np.argmin(boot_loss))] += 1

        summary["bootstrap_best_percent"] = 100.0 * win_counts / float(n_bootstrap)
        summary = summary.sort_values(
            ["equal_weight_loss", "rmse_m"], ascending=[True, True]
        ).reset_index(drop=True)
        summary["rank"] = np.arange(1, len(summary) + 1)
        summaries.append(summary)

    return pd.concat(summaries, ignore_index=True)


def leave_one_sequence_out_comparators(
    cases: pd.DataFrame,
    *,
    config_col: str = "config_id",
    seq_col: str = "seq",
    rmse_col: str = "rmse_m",
    w3r_col: str = "w3r_percent",
    percentiles: Sequence[float] = (5.0, 50.0, 95.0),
) -> pd.DataFrame:
    """Rank traditional settings out-of-sequence by joint RMSE-W3R percentile (P5/P50/P95).

    For each held-out solar sequence, candidate settings are ranked on all remaining
    sequences by ascending RMSE percentile and descending W3R percentile, averaged
    equally (lower joint score = better).
    """
    seq_cfg = (
        cases.groupby([seq_col, config_col], observed=True)[[rmse_col, w3r_col]]
        .mean()
        .reset_index()
    )
    rmse_mat = seq_cfg.pivot(index=seq_col, columns=config_col, values=rmse_col)
    w3r_mat = seq_cfg.pivot(index=seq_col, columns=config_col, values=w3r_col).reindex(
        index=rmse_mat.index, columns=rmse_mat.columns
    )
    configs = rmse_mat.columns.to_numpy()
    n_cfg = len(configs)
    records: list[dict[str, object]] = []

    for held_out_seq in rmse_mat.index:
        train_rmse = rmse_mat.drop(index=held_out_seq).mean(axis=0)
        train_w3r = w3r_mat.drop(index=held_out_seq).mean(axis=0)
        rmse_pct = (train_rmse.rank(ascending=True, method="average") - 1.0) / max(n_cfg - 1, 1) * 100.0
        w3r_pct = (train_w3r.rank(ascending=False, method="average") - 1.0) / max(n_cfg - 1, 1) * 100.0
        joint_score = 0.5 * (rmse_pct + w3r_pct)
        order = joint_score.sort_values(ascending=True).index.to_numpy()
        for q in percentiles:
            idx = int(round((q / 100.0) * (n_cfg - 1)))
            chosen = order[min(max(idx, 0), n_cfg - 1)]
            records.append(
                {
                    seq_col: held_out_seq,
                    "comparator": f"P{int(round(q))}",
                    "percentile": float(q),
                    config_col: chosen,
                    "held_out_rmse_m": float(rmse_mat.loc[held_out_seq, chosen]),
                    "held_out_w3r_percent": float(w3r_mat.loc[held_out_seq, chosen]),
                    "train_joint_percentile": float(joint_score.loc[chosen]),
                }
            )
    return pd.DataFrame(records)
