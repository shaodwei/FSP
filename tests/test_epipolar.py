"""Unit tests for Stage 1 (`epipolar`): Pure-RPC epipolar curve fitting and mapping persistence."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from epipolar.bounds import RigidFrame
from epipolar.coordinates import PixelWindow
from epipolar.curves import CurveLibrary, fit_parametric_curve
from epipolar.mapping import RectificationMapping, load_mapping


def test_fit_parametric_curve_and_library_evaluation() -> None:
    u = np.linspace(0.0, 100.0, 21)
    xy = np.column_stack((10.0 + u + 0.001 * u * u, 25.0 + 0.02 * u))
    coeff, orth = fit_parametric_curve(u, xy, u_center=50.0, u_scale=50.0, degree=2)
    assert coeff.shape == (2, 3)
    assert np.max(np.abs(orth)) < 1e-9

    anchors = np.array([0.0, 100.0], dtype=np.float64)
    coeffs = np.stack([coeff, coeff], axis=0)
    lib = CurveLibrary(
        anchors_v=anchors,
        coefficients=coeffs,
        u_center=50.0,
        u_scale=50.0,
        u_min=0.0,
        u_max=100.0,
        fallback=np.zeros(2, dtype=bool),
    )
    pts = lib.evaluate([0.0, 50.0, 100.0], [20.0, 50.0, 80.0])
    np.testing.assert_allclose(pts[:, 0], [10.0, 62.5, 120.0], atol=1e-9)


def test_rectification_mapping_save_and_load_roundtrip(tmp_path: Path) -> None:
    anchors = np.array([0.0, 32.0], dtype=np.float64)
    coeffs = np.zeros((2, 2, 3), dtype=np.float64)
    coeffs[:, 0, 1] = 1.0
    coeffs[1, 1, 0] = 32.0
    lib = CurveLibrary(anchors, coeffs, 0.0, 1.0, 0.0, 40.0, np.zeros(2, dtype=bool))
    frame = RigidFrame(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros(2))
    win = PixelWindow(0.0, 0.0, 41, 33)
    mapping = RectificationMapping(
        left=lib,
        right=lib,
        left_frame=frame,
        right_frame=frame,
        canvas_min=np.zeros(2),
        output_size=(41, 33),
        left_window=win,
        right_window=win,
        rpc_is_local=True,
    )
    saved = mapping.save(tmp_path / "curve_parameters.npz")
    reloaded = load_mapping(saved)
    assert reloaded.output_size == (41, 33)
    uv = np.array([[10.0, 16.0]])
    np.testing.assert_allclose(reloaded.rect_to_rpc("left", uv), mapping.rect_to_rpc("left", uv))
