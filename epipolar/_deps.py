from __future__ import annotations

import importlib


def _import(name: str):
    return importlib.import_module(name)


rpcfast = _import("rpcfast")


def load_cv2():
    return _import("cv2")
