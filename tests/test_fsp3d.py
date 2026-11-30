"""Unit tests for Stage 2 (`fsp3d`): Pair planning, normalization, curves, tiling, and plugins."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from epipolar.curves import CurveLibrary
from fsp3d import config as configuration
from fsp3d.curves import RowCurves
from fsp3d.dl_plugins._shared import percentile_uint8, standardize
from fsp3d.normalization import normalize_stereo_pair
from fsp3d.plugin_runtime import PluginSpec
from fsp3d.stereo_tiling import StereoTilePlan, pad_source_window, validate_complete_coverage


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pair_3d_example_config_loads_and_expands() -> None:
    cfg = configuration.load(REPO_ROOT / "configs" / "pair_3d_example.yaml")
    assert cfg.match_backend == "mgm"
    assert len(cfg.pairs) == 1
    assert cfg.pairs[0].convergence_angle_deg == pytest.approx(40.0)
    assert len(cfg.variants) == 1
    params = cfg.variants[0].parameters
    assert (params["measure"], params["window"], params["P1"], params["P2"]) == ("ncc", 5, 16, 256)


def test_ratio_grid_and_derived_expression_expansion() -> None:
    doc = {
        "match": {
            "grid": {"measure": ["census", "ncc"], "window": [3, 5], "P1": [8, 16], "P2_P1_ratio": [8, 16]},
            "derived": {"P2": "P1 * P2_P1_ratio"},
        }
    }
    variants = configuration._expand_variants(doc, backend="mgm")
    assert len(variants) == 16
    assert all("P2_P1_ratio" not in v.parameters for v in variants)
    assert {v.parameters["P2"] // v.parameters["P1"] for v in variants} == {8, 16}


def test_joint_radiometric_normalization_preserves_valid_contrast() -> None:
    left = np.linspace(100.0, 500.0, 64, dtype=np.float32).reshape(8, 8)
    right = left * 1.1 + 15.0
    mask = np.ones((8, 8), dtype=bool)
    mask[0, 0] = False
    norm_l, norm_r, info = normalize_stereo_pair(left, right, mask, mask)
    assert norm_l.dtype == np.float32 and norm_r.dtype == np.float32
    assert np.isnan(norm_l[0, 0])
    assert np.isfinite(norm_l[mask]).all()
    assert info.scale > 0


def test_row_curves_exact_coordinate_evaluation() -> None:
    rows = np.array([0.0, 10.0], dtype=np.float64)
    coeffs = np.zeros((2, 2, 3), dtype=np.float64)
    coeffs[:, 0] = [5.0, 1.0, 0.0]
    coeffs[0, 1] = [0.0, 0.0, 0.0]
    coeffs[1, 1] = [10.0, 0.0, 0.0]
    lib = CurveLibrary(rows, coeffs, 0.0, 1.0, 0.0, 20.0, np.zeros(2, dtype=bool))
    rc = RowCurves.build(lib, height=11)
    cols = np.array([2.0, 7.0], dtype=np.float64)
    r_idx = np.array([3, 8], dtype=np.int64)
    xy = rc.evaluate(cols, r_idx)
    ref = lib.evaluate(cols, r_idx.astype(np.float64))
    np.testing.assert_allclose(xy, ref, atol=1e-12)


def test_disparity_aware_center_core_tiling_plan() -> None:
    plan = StereoTilePlan.build(
        (4846, 4886),
        window=1024,
        core=640,
        stride=384,
        reserve=64,
        disparity_min=-128,
        disparity_max=128,
        feather_pixels=128,
    )
    validate_complete_coverage(plan)
    report = plan.report()
    assert report["tile_count"] == 144
    tile0 = plan.tiles[0]
    source = np.ones((tile0.source_y1 - tile0.source_y0, tile0.source_x1 - tile0.source_x0), dtype=np.float32)
    padded = pad_source_window(source, tile0, "reflect")
    assert padded.shape == (1024, 1024)


def test_dl_plugin_spec_checksum_and_preprocessing(tmp_path: Path) -> None:
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    valid = np.ones_like(arr, dtype=bool)
    z = standardize(arr, valid)
    p = percentile_uint8(arr, valid)
    assert np.isclose(float(z.mean()), 0.0, atol=1e-5)
    assert 0.0 <= float(p.min()) and float(p.max()) <= 255.0

    ckpt = tmp_path / "weights" / "model.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"synthetic-checkpoint")
    digest = sha256(b"synthetic-checkpoint").hexdigest()
    (tmp_path / "adapter.py").write_text("class Adapter:\n    def __init__(self, spec): self.spec = spec\n", encoding="utf-8")
    (tmp_path / "plugin.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "test-plugin",
                "version": "1.0",
                "adapter": "adapter.py:Adapter",
                "checkpoint": "weights/model.pt",
                "checkpoint_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    spec = PluginSpec.load(tmp_path)
    assert spec.validate() == digest
