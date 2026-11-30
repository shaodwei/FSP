"""CLI-level orchestration; stage modules remain independently callable."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from . import engine, mosaic, qa
from .config import Config, PairJob, Scene
from .inputs import load_tiles, prepare
from .provenance import stage_document, write_json


def pair_root(config: Config, scene: Scene, pair: PairJob) -> Path:
    return config.output / "scenes" / scene.id / "pairs" / pair.id


def plan(config: Config) -> dict:
    started = perf_counter()
    jobs = [{"scene_id": scene.id, "site": scene.site, "pair_id": pair.id,
             "views": [pair.left.id, pair.right.id], "crop": str(pair.crop.directory),
             "output": str(pair_root(config, scene, pair))}
            for scene in config.scenes for pair in scene.pairs]
    document = {"schema": "fsp-dsm-plan/v1", "product": "FSP-DSM",
                "version": "0.2.0", "config": str(config.path),
                "config_fingerprint": config.fingerprint(), "jobs": jobs,
                "counts": {"scenes": len(config.scenes), "pairs": len(jobs)}}
    write_json(config.output / "00_plan" / "plan.json", document)
    write_json(config.output / "00_plan" / "stage.json", stage_document(
        stage="plan", status="pass", started=started, inputs={"config": str(config.path)},
        parameters={"engine_interface": config.engine.interface},
        checks={"unique_jobs": len({(item['scene_id'], item['pair_id']) for item in jobs}) == len(jobs)},
        outputs={"plan": str(config.output / "00_plan" / "plan.json")},
    ))
    return document


def run_pair(config: Config, scene: Scene, pair: PairJob, *, stop_after: str | None = None) -> dict:
    root = pair_root(config, scene, pair)
    tiles, crs, _ = prepare(pair, root / "10_prepare")
    if stop_after == "prepare":
        return {"status": "pass", "tile_count": len(tiles)}
    engine_run = engine.run(config, pair, tiles, root / "20_engine", site=scene.site)
    if stop_after == "engine":
        return engine_run
    variants = engine_run.get("variants", [])
    if not variants:
        raise ValueError("FSP-3D run contains no declared variants")
    outputs = []
    for variant in variants:
        match_id = variant["match_id"]
        variant_root = root / "variants" / match_id
        tiled = mosaic.build_variant(config, pair, tiles, crs, engine_run, match_id,
                                     variant_root / "30_mosaic")
        if stop_after == "mosaic":
            outputs.append({"match_id": match_id, "mosaic": tiled})
            continue
        quality = qa.analyze(tiled, variant_root / "40_qa")
        outputs.append({"match_id": match_id, "mosaic": tiled, "qa": quality})
    status = "fail" if any(item.get("qa", {}).get("status") == "fail" for item in outputs) \
        else ("partial" if any(item["mosaic"]["status"] == "partial" for item in outputs) else "pass")
    result = {"scene_id": scene.id, "pair_id": pair.id, "status": status,
              "engine_status": engine_run.get("status"), "variants": outputs}
    write_json(root / "pair.json", result)
    return result


def run(config: Config, *, scene_id: str | None = None, pair_id: str | None = None,
        stop_after: str | None = None) -> dict:
    plan(config)
    results = []
    for scene in config.scenes:
        if scene_id is not None and scene.id != scene_id:
            continue
        for pair in scene.pairs:
            if pair_id is not None and pair.id != pair_id:
                continue
            results.append(run_pair(config, scene, pair, stop_after=stop_after))
    if not results:
        raise ValueError("no FSP-DSM job matches the requested scene/pair filter")
    status = "fail" if any(item.get("status") == "fail" for item in results) \
        else ("partial" if any(item.get("status") == "partial" for item in results) else "pass")
    summary = {"schema": "fsp-dsm-run/v1", "product": "FSP-DSM", "version": "0.2.0",
               "status": status, "config_fingerprint": config.fingerprint(), "results": results}
    write_json(config.output / "fsp_dsm.json", summary)
    return summary


def run_stage(config: Config, stage: str, *, scene_id: str | None = None,
              pair_id: str | None = None) -> dict:
    """Run one explicit stage from its documented file inputs."""
    if stage not in {"prepare", "engine", "mosaic", "qa"}:
        raise ValueError(f"unsupported stage: {stage}")
    results = []
    for scene in config.scenes:
        if scene_id is not None and scene.id != scene_id:
            continue
        for pair in scene.pairs:
            if pair_id is not None and pair.id != pair_id:
                continue
            root = pair_root(config, scene, pair)
            if stage == "prepare":
                tiles, crs, _ = prepare(pair, root / "10_prepare")
                results.append({"scene_id": scene.id, "pair_id": pair.id,
                                "status": "pass", "tiles": len(tiles), "crs": crs.to_string()})
                continue
            tiles, crs, _ = load_tiles(pair)
            if stage == "engine":
                report = engine.run(config, pair, tiles, root / "20_engine", site=scene.site)
                results.append({"scene_id": scene.id, "pair_id": pair.id,
                                "status": report["status"]})
                continue
            engine_path = root / "20_engine" / "run" / "run.json"
            if not engine_path.is_file():
                raise FileNotFoundError(f"engine stage input does not exist: {engine_path}")
            engine_run = json.loads(engine_path.read_text(encoding="utf-8"))
            variant_results = []
            for variant in engine_run.get("variants", []):
                match_id = variant["match_id"]
                variant_root = root / "variants" / match_id
                if stage == "mosaic":
                    result = mosaic.build_variant(config, pair, tiles, crs, engine_run, match_id,
                                                  variant_root / "30_mosaic")
                else:
                    mosaic_path = variant_root / "30_mosaic" / "mosaic" / "mosaic.json"
                    if not mosaic_path.is_file():
                        raise FileNotFoundError(f"mosaic stage input does not exist: {mosaic_path}")
                    result = qa.analyze(json.loads(mosaic_path.read_text(encoding="utf-8")),
                                        variant_root / "40_qa")
                variant_results.append({"match_id": match_id, "status": result["status"]})
            pair_status = "fail" if any(item["status"] == "fail" for item in variant_results) \
                else ("partial" if any(item["status"] == "partial" for item in variant_results) else "pass")
            results.append({"scene_id": scene.id, "pair_id": pair.id,
                            "status": pair_status, "variants": variant_results})
    if not results:
        raise ValueError("no FSP-DSM job matches the requested scene/pair filter")
    status = "fail" if any(item["status"] == "fail" for item in results) \
        else ("partial" if any(item["status"] == "partial" for item in results) else "pass")
    return {"schema": "fsp-dsm-stage-run/v1", "stage": stage,
            "status": status, "results": results}
