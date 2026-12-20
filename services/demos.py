"""Precomputed demo results (default 'Demo mode').

Demo files are produced offline by ``scripts/precompute_demos.py`` using the
same service code as live runs, so they are genuine results - but they are
always labelled ``mode: "precomputed"`` and carry provenance (when, on what
hardware, with which library versions). They are never presented as live.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from config import Config
from services import reconstruction
from utils.errors import NotFoundError

DEMO_FILES = {"fashion_pca": "fashion_pca.json", "fashion_tsne": "fashion_tsne.json", "fashion_compare": "fashion_compare.json"}
DEMO_IDS = (*DEMO_FILES, "fashion_reconstruction")
_LOCK = threading.Lock()
_CACHE: dict[str, dict[str, Any]] = {}


def load_demo(cfg: Config, demo_id: str) -> dict[str, Any]:
    if demo_id not in DEMO_IDS:
        raise NotFoundError(f"Unknown demo '{demo_id}'. Available: {', '.join(DEMO_IDS)}.", code="unknown_demo")
    if demo_id == "fashion_reconstruction":
        return reconstruction.lab_overview(cfg)
    path = cfg.precomputed_dir / DEMO_FILES[demo_id]
    key = f"{path}:{path.stat().st_mtime_ns}" if path.exists() else str(path)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        if not path.exists():
            raise NotFoundError("Precomputed demo assets are missing. Run: python scripts/precompute_demos.py", code="demo_unavailable")
        data = json.loads(path.read_text(encoding="utf-8"))
        _CACHE.clear()                        # keep at most the most recently used demo files small in RAM
        _CACHE[key] = data
        return data
