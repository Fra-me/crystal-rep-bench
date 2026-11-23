"""Matbench -> processed jsonl.gz. Runs in the analysis environment (needs matminer)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import PROCESSED, data_config
from ..io import write_records


def processed_path(task: str):
    return PROCESSED / f"{task}.jsonl.gz"


def prepare_task(task: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a Matbench dataset, filter by size, optionally subsample, write it. Returns stats."""
    from matminer.datasets import load_dataset

    cfg = cfg or data_config()
    tcfg = cfg["tasks"][task]
    df = load_dataset(tcfg["dataset"])
    n_raw = len(df)

    # Stable ids that survive filtering/subsampling: position in the original Matbench table.
    df = df.reset_index(drop=True)
    df["id"] = [f"mb-{task}-{i:06d}" for i in range(len(df))]
    df["natoms"] = df["structure"].apply(len)

    max_atoms = cfg.get("max_atoms")
    if max_atoms:
        df = df[df["natoms"] <= max_atoms]
    n_size_ok = len(df)

    sub = tcfg.get("subsample")
    if sub and len(df) > sub:
        rng = np.random.default_rng(cfg.get("seed", 0))
        df = df.iloc[np.sort(rng.choice(len(df), size=sub, replace=False))]

    # Dict access (not itertuples): target names like "log10(G_VRH)" are not valid attributes.
    records = (
        {
            "id": r["id"],
            "target": float(r[tcfg["target"]]),
            "natoms": int(r["natoms"]),
            "structure": r["structure"],
        }
        for r in df.to_dict("records")
    )
    n_written = write_records(processed_path(task), records)
    return {
        "task": task,
        "raw": n_raw,
        "after_size_filter": n_size_ok,
        "written": n_written,
        "max_atoms": max_atoms,
        "subsample": sub,
    }
