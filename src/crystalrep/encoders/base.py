"""Common encoder interface.

An encoder maps a pymatgen Structure to a dict of fixed-length vectors:
    "mean"   : mean over atoms of per-atom features        (always present)
    "std"    : std over atoms of per-atom features         (if per-atom features exist)
    "native" : the model's own crystal-level readout       (if the model has one)
Heavy libraries are imported inside `load()`, so importing this package never needs torch.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pymatgen.core import Structure


def pool_atom_features(feats: np.ndarray) -> dict[str, np.ndarray]:
    feats = np.asarray(feats, dtype=np.float64).reshape(feats.shape[0], -1)
    if feats.shape[0] == 0:
        raise ValueError("Structure has no atoms")
    return {"mean": feats.mean(axis=0), "std": feats.std(axis=0)}


class Encoder(ABC):
    name: str = "encoder"
    package: str | None = None  # distribution whose version enters the cache key

    def __init__(self, device: str = "cpu", **params: Any):
        self.device = device
        self.params = params
        self._loaded = False

    # -- identity ----------------------------------------------------------------------
    def package_version(self) -> str:
        if self.package is None:
            return "none"
        from importlib.metadata import version

        return version(self.package)

    def meta(self) -> dict[str, Any]:
        """Everything that determines the embedding values (device deliberately excluded)."""
        return {
            "encoder": self.name,
            "params": self.params,
            "package": self.package,
            "package_version": self.package_version(),
        }

    def cache_key(self) -> str:
        digest = hashlib.sha256(json.dumps(self.meta(), sort_keys=True).encode()).hexdigest()
        return f"{self.name}-{digest[:8]}"

    # -- computation -------------------------------------------------------------------
    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    @abstractmethod
    def load(self) -> None:
        """Import libraries and load weights."""

    def atom_features(self, structure: Structure) -> np.ndarray:
        raise NotImplementedError

    def embed(self, structure: Structure) -> dict[str, np.ndarray]:
        self.ensure_loaded()
        return pool_atom_features(self.atom_features(structure))
