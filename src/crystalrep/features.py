"""Load targets and cached embeddings as aligned (X, y) arrays. Analysis env only.

Encoder specs:
    "mace_mp_small"          one encoder
    "soap_geom+magpie"       several encoders, features concatenated column-wise
    "dummy"                  no features (used by the mean-predictor baseline)
Pooling: "mean", "std", "mean_std", "native". Encoders that only store "mean" (Magpie)
fall back to it, so "soap_geom+magpie" with pooling "mean_std" works as expected.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .config import EMBEDDINGS
from .data.matbench import processed_path
from .io import iter_records


@dataclass(frozen=True)
class TaskData:
    task: str
    ids: np.ndarray  # (n,)
    y: np.ndarray  # (n,)
    chemsys: np.ndarray  # (n,) e.g. "Li-P-S"
    natoms: np.ndarray  # (n,)


@cache
def load_task(task: str) -> TaskData:
    ids, y, chemsys, natoms = [], [], [], []
    for rec in iter_records(processed_path(task)):
        ids.append(rec["id"])
        y.append(rec["target"])
        chemsys.append(rec["structure"].composition.chemical_system)
        natoms.append(len(rec["structure"]))
    return TaskData(task, np.array(ids), np.array(y, float), np.array(chemsys), np.array(natoms))


def find_cache(encoder: str, task: str) -> Path:
    """cache/embeddings/<encoder>-<hash>/<task>/embeddings.npz; refuses ambiguous matches."""
    hits = sorted(EMBEDDINGS.glob(f"{encoder}-????????/{task}/embeddings.npz"))
    if not hits:
        raise FileNotFoundError(f"No embeddings for {encoder}/{task} under {EMBEDDINGS}")
    if len(hits) > 1:
        raise RuntimeError(
            f"Several cached versions of {encoder}/{task}: {[h.parent.parent.name for h in hits]}. "
            "Delete the stale one(s)."
        )
    return hits[0]


def _load_one(encoder: str, task: str, pooling: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(find_cache(encoder, task)) as f:
        ids = f["ids"]
        if pooling == "mean_std":
            parts = [f["mean"]] + ([f["std"]] if "std" in f.files else [])
            X = np.concatenate(parts, axis=1)
        elif pooling in f.files:
            X = f[pooling]
        elif pooling == "std" or "mean" not in f.files:
            raise KeyError(f"{encoder}/{task} has no '{pooling}' features (has {f.files})")
        else:
            X = f["mean"]
    return ids, X.astype(np.float32)


def load_text_features(
    task: str, variant: str, model: str | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(ids, X, meta) of cached text embeddings for one text variant; meta names the encoder."""
    import json

    from .config import CACHE

    pattern = f"{model or '*'}-????????/{task}/{variant}/embeddings.npz"
    hits = sorted((CACHE / "text_embeddings").glob(pattern))
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected one text-embedding cache for {task}/{variant} (model={model}), found "
            f"{[str(h) for h in hits]}. Pass model= to choose."
        )
    meta = json.loads((hits[0].parent / "meta.json").read_text())
    with np.load(hits[0]) as f:
        return f["ids"], f["mean"].astype(np.float32), meta


def load_features(spec: str, task: str, pooling: str = "mean") -> np.ndarray:
    """Feature matrix aligned row-by-row with `load_task(task).ids`."""
    data = load_task(task)
    if spec == "dummy":
        return np.zeros((len(data.ids), 1), np.float32)
    blocks = []
    for enc in spec.split("+"):
        ids, X = _load_one(enc, task, pooling)
        row = {i: k for k, i in enumerate(ids.tolist())}
        missing = [i for i in data.ids if i not in row]
        if missing:
            raise ValueError(f"{enc}/{task}: {len(missing)} structures have no embedding")
        blocks.append(X[[row[i] for i in data.ids]])
    return np.concatenate(blocks, axis=1)
