"""Paths, seeds and result serialisation shared by every experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20141223  # publication date of eLife 3:e04811


def results_path(name: str) -> Path:
    p = ROOT / "results" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def figures_path(name: str) -> Path:
    p = ROOT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def rng_for(label: str) -> np.random.Generator:
    """Independent, reproducible stream per experiment, derived from the master seed."""
    digest = hashlib.sha256(f"{MASTER_SEED}:{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(name: str, obj) -> Path:
    p = results_path(name)
    p.write_text(json.dumps(obj, indent=2, default=_default, ensure_ascii=False))
    return p
