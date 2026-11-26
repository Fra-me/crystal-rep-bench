"""Diagnose suspicious MLIP relaxations in Module 3b.

1) Pick the worst outliers of one model (analysis env, after analyze_lpsco.py):
       python scripts/diag_lpsco.py pick --model orb_v3_cons_omat --n 4
   prints a comma-separated id list (worst under- and over-estimates + one well-behaved control)

2) Re-relax them saving final geometries (in each model's env), e.g.
       envs/.venv-orb/bin/python  scripts/relax_lpsco.py --model orb_v3_cons_omat --diag --ids <ids>
       envs/.venv-mace/bin/python scripts/relax_lpsco.py --model mace_mp_small    --diag --ids <ids>

3) Cross-check every saved geometry with another model (in that model's env):
       envs/.venv-mace/bin/python scripts/diag_lpsco.py crosscheck --model mace_mp_small
   For each final structure: shortest interatomic distance, and the checker model's energy.
   If the checker says model A's "minimum" lies far above the checker's own minimum for the
   same starting structure, model A relaxed into a region the checker considers unphysical.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from crystalrep.config import RESULTS, load_yaml

DIAG = RESULTS / "lpsco" / "diag"


def pick(args) -> None:
    import pandas as pd

    df = pd.read_csv(RESULTS / "lpsco" / "configs.csv")
    d = df[(df.model == args.model) & (df.x > 0) & (df.x < 1) & df.converged].copy()
    d["err"] = d.ef_relaxed - d.ef_dft
    d = d.sort_values("err")
    k = args.n // 2
    control = d.iloc[(d.err.abs()).argsort()].iloc[0]
    chosen = pd.concat([d.head(k), d.tail(args.n - k), control.to_frame().T]).drop_duplicates("id")
    print(chosen[["id", "x", "ef_dft", "ef_relaxed", "err"]].to_string(index=False))
    print("\nIDS=" + ",".join(chosen.id))


def crosscheck(args) -> None:
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    from crystalrep.calculators import build_calculator

    m = load_yaml("lpsco.yaml")["models"][args.model]
    calc = build_calculator(m["kind"], m["params"])
    rows = []
    for src_dir in sorted(p for p in DIAG.iterdir() if p.is_dir()):
        for f in sorted(src_dir.glob("*.json")):
            rec = json.loads(f.read_text())
            s = Structure.from_dict(rec["structure"])
            dist = s.distance_matrix + np.eye(len(s)) * 1e9
            atoms = AseAtomsAdaptor.get_atoms(s)
            atoms.calc = calc
            rows.append({
                "id": rec["id"], "relaxed_by": src_dir.name, "steps": rec["steps"],
                "converged": rec["converged"], "dV%": round(100 * rec["volume_change"], 1),
                "min_dist": round(float(dist.min()), 3),
                f"E[{args.model}] meV/atom": round(1000 * atoms.get_potential_energy() / len(s), 1),
            })  # fmt: skip
    import pandas as pd

    out = pd.DataFrame(rows).sort_values(["id", "relaxed_by"])
    col = f"E[{args.model}] meV/atom"
    # Same starting structure, different relaxers: energy relative to the lowest geometry found.
    out["vs best geometry"] = out[col] - out.groupby("id")[col].transform("min")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    out.to_csv(DIAG / f"crosscheck_{args.model}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=4)
    c = sub.add_parser("crosscheck")
    c.add_argument("--model", required=True)
    args = ap.parse_args()
    {"pick": pick, "crosscheck": crosscheck}[args.cmd](args)


if __name__ == "__main__":
    main()
