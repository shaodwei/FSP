"""Unit tests for Canopy DSM Evaluation (`fsp_dsm.evaluation`) & Table S1 Pareto Selection."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
import yaml

from fsp_dsm.evaluation import (
    EdgeConfig,
    EvaluationConfig,
    GrossErrorConfig,
    equal_weight_joint_loss,
    evaluate_scene,
    leave_one_sequence_out_comparators,
    select_configuration_pareto,
    strict_pareto_mask,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_geotiff(path: Path, array: np.ndarray) -> None:
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32618",
        "transform": from_origin(364000.0, 4305000.0, 1.0, 1.0),
        "nodata": np.nan,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(np.float32), 1)


def test_canopy_rmse_3x_gate_and_w3r_protocol(tmp_path: Path) -> None:
    shape = (20, 20)
    chm = np.full(shape, 15.0, dtype=np.float32)
    chm[:4, :] = 0.5  # Ground (CHM < 2 m)
    ref_dsm = np.full(shape, 40.0, dtype=np.float32)

    gen_dsm = ref_dsm.copy()
    gen_dsm[4:16, :] += 1.0
    gen_dsm[16:19, :] += 4.5
    gen_dsm[19, :16] = np.nan
    gen_dsm[19, 16:] += 30.0

    _write_geotiff(tmp_path / "chm.tif", chm)
    _write_geotiff(tmp_path / "ref.tif", ref_dsm)
    _write_geotiff(tmp_path / "gen.tif", gen_dsm)

    res = evaluate_scene(
        generated_dsm=tmp_path / "gen.tif",
        reference_dsm=tmp_path / "ref.tif",
        chm=tmp_path / "chm.tif",
        output_root=tmp_path / "eval_out",
        site="SERC",
        scene_id="seq00",
        case_id="NCC-W5-P1=16-P2=256",
        config=EvaluationConfig(
            vegetation_threshold_m=2.0,
            edge=EdgeConfig(source_border_pixels=0, source_gsd_m=0.5),
            gross_error=GrossErrorConfig(multiplier=3.0),
            completeness_threshold_m=3.0,
        ),
    )
    assert res.summary["reference_vegetation_count"] == 320
    assert res.summary["w3r_percent"] == pytest.approx(75.0)
    assert res.summary["gross_error_rejected_count"] == 4
    assert res.summary["rmse_m"] < 2.5


def test_pareto_selector_and_table_s1_configs() -> None:
    rows = []
    rng = np.random.default_rng(7)
    for seq in range(12):
        for pair_id in ("vm10__vp30", "vm30__vp10"):
            for cid, method, win, p1, p2, r0, w0 in [
                ("NCC-W5-P1=16-P2=256", "NCC", 5, 16, 256, 2.45, 77.0),
                ("Census-W5-P1=8-P2=32", "Census", 5, 8, 32, 3.80, 68.0),
            ]:
                rows.append(
                    {
                        "site": "SERC",
                        "convergence_angle_deg": 40,
                        "seq": seq,
                        "pair_id": pair_id,
                        "config_id": cid,
                        "method": method,
                        "window_level": win,
                        "P1": p1,
                        "P2": p2,
                        "rmse_m": r0 + float(rng.normal(0.0, 0.03)),
                        "w3r_percent": w0 + float(rng.normal(0.0, 0.1)),
                    }
                )
    df = pd.DataFrame(rows)
    out = select_configuration_pareto(df, n_bootstrap=200, seed=20260847)
    assert out.iloc[0]["config_id"] == "NCC-W5-P1=16-P2=256"
    assert out.iloc[0]["bootstrap_best_percent"] == pytest.approx(100.0)
    assert strict_pareto_mask([2.4, 3.1], [77.0, 68.0]).tolist() == [True, False]
    assert equal_weight_joint_loss([2.0, 4.0], [80.0, 60.0]).tolist() == pytest.approx([0.0, 1.0])

    loo = leave_one_sequence_out_comparators(df, percentiles=(5.0, 95.0))
    assert set(loo["comparator"]) == {"P5", "P95"}

    doc = yaml.safe_load((REPO_ROOT / "configs" / "recommended_sgm_settings.yaml").read_text(encoding="utf-8"))
    assert set(doc["forest_angle_recommendations"]) == {"GPNA", "SERC"}
    with (REPO_ROOT / "configs" / "recommended_sgm_settings.csv").open("r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 26
