"""Chunked, resumable on-disk stores for long overnight jobs.

A job writes small part files as it goes. If it crashes (or the laptop sleeps), rerunning
the same command skips every id already done. `finalize()` merges parts into one file.

    ArrayStore  -> per-structure dict of float vectors (embeddings), saved as float16 .npz
    TextStore   -> per-structure dict of strings (generated descriptions), saved as .jsonl.gz
Failures are recorded with their error message rather than aborting the run.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np


class _ChunkedStore:
    part_glob: str = ""

    def __init__(self, root: Path, chunk_size: int = 200, meta: dict[str, Any] | None = None):
        self.root = Path(root)
        self.parts_dir = self.root / "parts"
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self._buffer: list[tuple[str, Any]] = []
        self._failed: dict[str, str] = self._load_failed()
        if meta is not None:
            self._write_meta(meta)

    # -- bookkeeping -------------------------------------------------------------------
    def _write_meta(self, meta: dict[str, Any]) -> None:
        path = self.root / "meta.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old != meta:
                raise ValueError(
                    f"{path} was written with a different config. Delete {self.root} to recompute."
                )
        else:
            path.write_text(json.dumps(meta, indent=2, sort_keys=True))

    def _load_failed(self) -> dict[str, str]:
        path = self.root / "failed.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _next_part_path(self, suffix: str) -> Path:
        n = len(list(self.parts_dir.glob(self.part_glob)))
        return self.parts_dir / f"part_{n:05d}{suffix}"

    def done_ids(self) -> set[str]:
        return set(self._iter_part_ids()) | set(self._failed)

    # -- writing -----------------------------------------------------------------------
    def add(self, item_id: str, value: Any) -> None:
        self._buffer.append((item_id, value))
        if len(self._buffer) >= self.chunk_size:
            self.flush()

    def add_failure(self, item_id: str, error: str) -> None:
        self._failed[item_id] = error[:500]
        (self.root / "failed.json").write_text(json.dumps(self._failed, indent=1))

    def flush(self) -> None:
        if self._buffer:
            self._write_part(self._buffer)
            self._buffer = []

    # -- subclass hooks ----------------------------------------------------------------
    def _write_part(self, items: list[tuple[str, Any]]) -> None:
        raise NotImplementedError

    def _iter_part_ids(self):
        raise NotImplementedError


class ArrayStore(_ChunkedStore):
    part_glob = "part_*.npz"
    final_name = "embeddings.npz"

    def _write_part(self, items):
        keys = sorted(items[0][1])
        arrays = {"ids": np.array([i for i, _ in items])}
        for k in keys:
            arrays[k] = np.stack([np.asarray(v[k], dtype=np.float32) for _, v in items]).astype(
                np.float16
            )
        np.savez_compressed(self._next_part_path(".npz"), **arrays)

    def _iter_part_ids(self):
        for p in sorted(self.parts_dir.glob(self.part_glob)):
            with np.load(p) as f:
                yield from f["ids"].tolist()

    def finalize(self) -> Path:
        self.flush()
        parts = sorted(self.parts_dir.glob(self.part_glob))
        if not parts:
            raise RuntimeError(f"No embeddings written under {self.root}")
        merged: dict[str, list[np.ndarray]] = {}
        for p in parts:
            with np.load(p) as f:
                for k in f.files:
                    merged.setdefault(k, []).append(f[k])
        out = self.root / self.final_name
        np.savez_compressed(out, **{k: np.concatenate(v) for k, v in merged.items()})
        return out


class TextStore(_ChunkedStore):
    part_glob = "part_*.jsonl.gz"
    final_name = "texts.jsonl.gz"

    def _write_part(self, items):
        with gzip.open(self._next_part_path(".jsonl.gz"), "wt") as fh:
            for item_id, value in items:
                fh.write(json.dumps({"id": item_id, **value}) + "\n")

    def _iter_part_ids(self):
        for p in sorted(self.parts_dir.glob(self.part_glob)):
            with gzip.open(p, "rt") as fh:
                for line in fh:
                    yield json.loads(line)["id"]

    def finalize(self) -> Path:
        self.flush()
        out = self.root / self.final_name
        with gzip.open(out, "wt") as dst:
            for p in sorted(self.parts_dir.glob(self.part_glob)):
                with gzip.open(p, "rt") as src:
                    dst.writelines(src)
        return out


def load_embeddings(path: Path, pooling: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    """Return (ids, X). `pooling` is a stored key ("mean", "std", "native") or "mean_std"."""
    with np.load(path) as f:
        ids = f["ids"]
        if pooling == "mean_std":
            X = np.concatenate([f["mean"], f["std"]], axis=1)
        else:
            X = f[pooling]
    return ids, X.astype(np.float32)
