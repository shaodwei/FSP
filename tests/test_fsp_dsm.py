"""Unit tests for Stage 3 (`fsp_dsm`): Geographic tiling, core-only mosaicking, and unified CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import yaml

from fsp_dsm import config as dsm_config
from fsp_dsm.pipeline import run as run_dsm_pipeline
from fsp_dsm.unified_cli import main as unified_main


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_strip_dsm_example_config_validates() -> None:
    cfg = dsm_config.load(REPO_ROOT / "configs" / "strip_dsm_example.yaml")
    assert cfg.resolution_m == 1.0
    assert cfg.failure_policy == "preserve_nan"
    assert cfg.engine.match["base"]["stereo_tile_profile"] == "balanced"
    assert len(cfg.scenes) == 1
    assert cfg.scenes[0].pairs[0].id == "view_a__view_b"


def test_core_only_mosaic_conserves_cores_and_preserves_failed_nan(tmp_path: Path) -> None:
    crop = tmp_path / "crop"
    crop.mkdir(parents=True)
    project = {
        "plan_version": "geo-grid-rpc-crop/2",
        "grid_crs": "EPSG:32618",
        "grid": {"origin_x": 0.0, "origin_y": 0.0, "tile_size_x_m": 10.0, "tile_size_y_m": 10.0},
    }
    features = []
    for index in range(2):
        tile_id = f"test_i+{index:06d}_j+000000"
        features.append(
            {
                "type": "Feature",
                "geometry": None,
                "properties": {"grid_id": tile_id, "grid_i": index, "grid_j": 0, "pair_ready": True, "status": "complete"},
            }
        )
        tile_dir = crop / "tiles" / tile_id
        tile_dir.mkdir(parents=True)
        for name in ("left.tif", "right.tif", "left_rpc.txt", "right_rpc.txt"):
            (tile_dir / name).write_bytes(b"synthetic")
    (crop / "project.json").write_text(json.dumps(project), encoding="utf-8")
    (crop / "grid.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")

    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "pyproject.toml").write_text('[project]\nname="fsp3d"\nversion="1.2.0"\n', encoding="utf-8")
    script = tmp_path / "fake_engine.py"
    script.write_text(
        "from __future__ import annotations\n"
        "import argparse, json\n"
        "from pathlib import Path\n"
        "import numpy as np, rasterio, yaml\n"
        "from affine import Affine\n"
        "p = argparse.ArgumentParser(); p.add_argument('command'); p.add_argument('--config'); p.add_argument('--output')\n"
        "a = p.parse_args(); cfg = yaml.safe_load(Path(a.config).read_text()); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)\n"
        "pair_id = cfg['pairing']['allowed_pair_ids'][0]; results = []\n"
        "for index, region in enumerate(cfg['regions']):\n"
        "    west = index * 10 - 1; north = 11\n"
        "    path = out / region['id'] / pair_id / 'default__m_fake' / 'dsm_utm.tif'\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    data = np.full((12, 12), index + 1, dtype='float32')\n"
        "    if index == 1: data[1, 1] = np.nan\n"
        "    with rasterio.open(path, 'w', driver='GTiff', width=12, height=12, count=1, dtype='float32',\n"
        "                       crs='EPSG:32618', transform=Affine(1, 0, west, 0, -1, north), nodata=np.nan) as dst:\n"
        "        dst.write(data, 1)\n"
        "    results.append({'region_id': region['id'], 'pair_id': pair_id, 'match_id': 'm_fake', 'status': 'pass', 'dsm': str(path)})\n"
        "doc = {'status': 'pass', 'variants': [{'match_id': 'm_fake', 'name': 'default', 'parameters': {}}],\n"
        "       'results': results, 'counts': {'expected': len(cfg['regions']), 'pass': len(results)}}\n"
        "(out / 'run.json').write_text(json.dumps(doc), encoding='utf-8')\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "fsp_dsm.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "product": "FSP-DSM",
                "root": str(tmp_path),
                "output": "run",
                "engine": {
                    "root": str(engine),
                    "command": [sys.executable, str(script)],
                    "minimum_version": "1.2.0",
                    "match": {"backend": "mgm", "base": {"measure": "ncc", "window": 5, "P1": 16, "P2": 256}},
                },
                "scenes": [
                    {
                        "id": "scene",
                        "views": [{"id": "v00", "angle_deg": 0}, {"id": "vp20", "angle_deg": 20}],
                        "pairs": [{"views": ["v00", "vp20"], "crop": {"mode": "existing", "directory": str(crop)}}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = run_dsm_pipeline(dsm_config.load(cfg_path))
    assert result["status"] == "pass"
    product = result["results"][0]["variants"][0]["mosaic"]
    with rasterio.open(product["dsm"]) as src:
        values = src.read(1)
    assert values.shape == (10, 20)
    assert np.all(values[:, :10] == 1.0)
    assert np.isnan(values[0, 10])  # Core cell (1,1) in padded 12x12 tile maps to (0, 10) and stays NaN


def test_unified_fsp_cli_help_and_dispatch(capsys) -> None:
    rc = unified_main(["--help"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "epipolar" in captured.out and "3d" in captured.out and "dsm" in captured.out
