"""Environment-neutral structure storage.

Processed datasets are gzipped JSON-lines with one record per structure:
    {"id": str, "target": float | None, "structure": <pymatgen Structure.as_dict()>, ...}
Any encoder environment can read them with only pymatgen installed, which is what lets
encoders live in separate environments from the (heavy) data-preparation stack.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pymatgen.core import Structure


def write_records(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt") as fh:
        for rec in records:
            out = dict(rec)
            if isinstance(out.get("structure"), Structure):
                out["structure"] = out["structure"].as_dict()
            fh.write(json.dumps(out) + "\n")
            n += 1
    return n


def iter_records(path: Path, with_structure: bool = True) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if with_structure:
                rec["structure"] = Structure.from_dict(rec["structure"])
            else:
                rec.pop("structure", None)
            yield rec


def read_records(path: Path, with_structure: bool = True) -> list[dict[str, Any]]:
    return list(iter_records(path, with_structure=with_structure))
