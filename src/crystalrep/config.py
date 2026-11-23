"""Repository paths and config loading. Everything is relative to the repo root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("CRYSTALREP_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
TEXTS = DATA / "texts"
CACHE = ROOT / "cache"
EMBEDDINGS = CACHE / "embeddings"
RESULTS = ROOT / "results"


def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIGS / name) as fh:
        return yaml.safe_load(fh)


def data_config() -> dict[str, Any]:
    return load_yaml("data.yaml")


def encoder_config() -> dict[str, Any]:
    return load_yaml("encoders.yaml")
