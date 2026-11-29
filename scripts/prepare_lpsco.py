"""Resolve every DFT energy to its initial POSCAR, validate, and write data/lpsco/lpsco.jsonl.gz.

    python scripts/prepare_lpsco.py            [analysis env]

Prints every rejected row with the reason. Nothing is dropped silently.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml
from pymatgen.core import Structure

from crystalrep.config import DATA, ROOT, load_yaml
from crystalrep.io import write_records
from crystalrep.lpsco import build

OUT = DATA / "lpsco" / "lpsco.jsonl.gz"


def main() -> None:
    cfg = load_yaml("lpsco.yaml")
    # Machine-specific paths live in the git-ignored configs/lpsco.local.yaml.
    local = ROOT / "configs" / "lpsco.local.yaml"
    if local.exists():
        override = yaml.safe_load(local.read_text()) or {}
        cfg.update({k: override[k] for k in ("geomopt", "x0_poscars") if k in override})
    if not cfg.get("geomopt"):
        raise SystemExit("Set geomopt in configs/lpsco.local.yaml (see configs/lpsco.yaml)")
    missing = [d for d, p in cfg["x0_poscars"].items() if not p]
    if missing:
        raise SystemExit(f"Set x0_poscars for disorder {missing} in configs/lpsco.local.yaml")
    csvs = {d: ROOT / p for d, p in cfg["energy_csvs"].items()}
    good, bad = build(
        Path(cfg["geomopt"]), csvs, {d: Path(p) for d, p in cfg["x0_poscars"].items()}
    )

    print(f"resolved {len(good)} rows; rejected {len(bad)}")
    for r in bad:
        print(f"  [{r.disorder}%] {r.csv_path:32s} {r.issue}")
    print("per disorder:", dict(Counter(r.disorder for r in good)))

    records = (
        {
            "id": f"lpsco-{r.disorder}-{r.csv_path}",
            "disorder": r.disorder,
            "x": r.x,
            "sites": r.sites,
            "cfg": r.cfg,
            "site_counts": r.site_counts,
            "energy_dft": r.energy,
            "poscar": str(r.poscar),
            "structure": Structure.from_file(r.poscar),
        }
        for r in good
    )
    n = write_records(OUT, records)
    print(f"wrote {n} structures -> {OUT}")


if __name__ == "__main__":
    main()
