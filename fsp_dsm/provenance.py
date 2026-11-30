"""Small, deterministic provenance helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()[:length]


def file_fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def stage_document(*, stage: str, status: str, started: float, inputs: dict,
                   parameters: dict, checks: dict, outputs: dict,
                   error: str | None = None) -> dict:
    return {
        "schema": "fsp-dsm-stage/v1",
        "product": "FSP-DSM",
        "product_version": "0.2.0",
        "stage": stage,
        "status": status,
        "inputs": inputs,
        "parameters": parameters,
        "checks": checks,
        "outputs": outputs,
        "error": error,
        "timings_seconds": {"total": perf_counter() - started},
    }
