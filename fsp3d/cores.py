"""Bindings to validated geometry and native numeric cores.

Nothing here computes anything. It resolves, imports and fingerprints the cores
that own the numbers, so the rest of the package can stay pure Python:

    rectification   fsp3d/native/rpc_epipolar_rectifier
    normalization   fsp3d/native/mgm_normalization.py
    matching        fsp3d/native/mgm-mi-github_simd  (Linux executable)
    triangulation   fsp3d/native/rpctri_turbo        (C++ extension)
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import subprocess
import sys
import threading
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import rpcfast

_TRIANGULATION_LOCK = threading.Lock()
_IMPORT_LOCK = threading.Lock()


@contextmanager
def native_pool(threads: int):
    """Guard rpctri_turbo's process-wide thread pool.

    The pool has a single job slot, so two concurrent multi-threaded batches
    would overwrite each other's task and cursor. A single-threaded batch takes
    the pool's early-return path and runs entirely on the calling thread, which
    needs no lock -- and is what every worker gets once the thread budget is
    split, so the guard almost never serialises anything.
    """
    if threads <= 1:
        yield
    else:
        with _TRIANGULATION_LOCK:
            yield


def limit_opencv_threads(threads: int) -> int | None:
    """Cap the rectifier's OpenCV pool to one worker's share of the budget.

    `cv2.remap` otherwise takes the whole machine inside every concurrent pair
    prologue, which is the one place this pipeline could oversubscribe itself.
    """
    try:
        import cv2
    except ImportError:
        return None
    cv2.setNumThreads(max(1, int(threads)))
    return cv2.getNumThreads()


def _add_path(directory: Path) -> None:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


@lru_cache(maxsize=4)
def rectifier(source: Path):
    """Import the release rectification core from `source`."""
    with _IMPORT_LOCK:
        if (source / "epipolar").is_dir():
            _add_path(source)
        return importlib.import_module("epipolar")


@lru_cache(maxsize=4)
def normalizer(root: Path):
    """Return the joint non-clipping radiometric normalization module."""
    del root
    from . import normalization
    return normalization


@lru_cache(maxsize=4)
def triangulator(source: Path) -> tuple[object, Path]:
    """Import rpctri_turbo from `source` and return it with its compiled extension."""
    package = (source / "rpctri_turbo").resolve()
    with _IMPORT_LOCK:
        _add_path(source)
        module = importlib.import_module("rpctri_turbo")
    loaded = Path(module.__file__).resolve()
    if package not in loaded.parents:
        raise RuntimeError(f"rpctri_turbo was imported from {loaded}, expected {package}")
    binary = next((package / f"_native{suffix}"
                   for suffix in importlib.machinery.EXTENSION_SUFFIXES
                   if (package / f"_native{suffix}").is_file()), None)
    if binary is None:
        raise RuntimeError(f"compiled rpctri_turbo extension not found under {package}; "
                           "run scripts/build_native.sh")
    return module, binary


@lru_cache(maxsize=64)
def read_rpc(path: Path):
    """Parsed RPC models are immutable and shared by every variant of a pair."""
    return rpcfast.read_rpc(str(path))


def localize(rpc, x, y, height):
    return rpcfast.localize(rpc, x, y, height)


@lru_cache(maxsize=8)
def _fingerprint(path: str, size: int, mtime_ns: int) -> str:
    digest = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: str | Path) -> str:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _fingerprint(str(resolved), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _mgm_version(executable: str, fingerprint_: str) -> str:
    completed = subprocess.run([executable, "--version"], capture_output=True,
                               text=True, timeout=30)
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"MGM version query failed ({completed.returncode}): {detail[-500:]}")
    version = completed.stdout.strip()
    if not version:
        raise RuntimeError("MGM version query returned empty output")
    return version


def mgm_version(executable: Path) -> str:
    if not executable.is_file():
        raise FileNotFoundError(f"MGM executable is missing: {executable}")
    if sys.platform == "win32" and executable.read_bytes()[:4] == b"\x7fELF":
        resolved = executable.resolve()
        drive = resolved.drive.rstrip(":").lower()
        wsl_exe = f"/mnt/{drive}/{resolved.as_posix().split(':', 1)[1].lstrip('/')}"
        completed = subprocess.run(["wsl.exe", wsl_exe, "--version"], capture_output=True, text=True, timeout=30)
        if completed.returncode:
            raise RuntimeError(f"MGM version query failed ({completed.returncode})")
        return completed.stdout.strip()
    return _mgm_version(str(executable.resolve()), fingerprint(executable))
