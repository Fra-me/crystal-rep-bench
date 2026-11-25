"""Relax every LPSCO configuration with one MLIP (positions + cell, like ISIF=3). Resumable.

Run from the model's own environment (configs/lpsco.yaml -> models -> env):

    envs/.venv-mace/bin/python   scripts/relax_lpsco.py --model mace_mp_small --benchmark 3
    envs/.venv-chgnet/bin/python scripts/relax_lpsco.py --model chgnet --threads 3
    envs/.venv-orb/bin/python    scripts/relax_lpsco.py --model orb_v3_cons_omat --threads 3

Per structure it records the single-point energy of the *initial* POSCAR (zero-shot, no
relaxation) and the relaxed energy, steps, convergence and volume change.
Output: results/lpsco/<model>__<optimizer>__fmax<fmax>.jsonl.gz  (settings in the name)

    --benchmark N --fmax 0.02   relax N random doped structures, print energies, write nothing
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import warnings

from pymatgen.io.ase import AseAtomsAdaptor

from crystalrep.calculators import build_calculator
from crystalrep.config import DATA, RESULTS, load_yaml
from crystalrep.io import iter_records

warnings.filterwarnings("ignore")


def relax_one(atoms, calc, fmax: float, max_steps: int, optimizer: str = "FIRE") -> dict:
    from ase import optimize
    from ase.filters import FrechetCellFilter

    atoms.calc = calc
    e_init = float(atoms.get_potential_energy())
    v0 = atoms.get_volume()
    opt = getattr(optimize, optimizer)(FrechetCellFilter(atoms), logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))
    return {
        "e_initial": e_init,
        "e_relaxed": float(atoms.get_potential_energy()),
        "steps": int(opt.nsteps),
        "converged": converged,
        "volume_change": float(atoms.get_volume() / v0 - 1),
        "fmax_final": float(abs(atoms.get_forces()).max()),
    }


def main() -> None:
    cfg = load_yaml("lpsco.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(cfg["models"]))
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--benchmark", type=int, default=None, help="relax N structures, write nothing")
    ap.add_argument("--fmax", type=float, default=None, help="override configs/lpsco.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--optimizer", default=None, choices=["FIRE", "LBFGS", "BFGS"])
    args = ap.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    m = cfg["models"][args.model]
    calc = build_calculator(m["kind"], m["params"])
    fmax = args.fmax or cfg["relax"]["fmax"]
    max_steps = args.max_steps or cfg["relax"]["max_steps"]
    optimizer = args.optimizer or cfg["relax"]["optimizer"]

    out = RESULTS / "lpsco" / f"{args.model}__{optimizer}__fmax{fmax:g}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not args.benchmark:
        with gzip.open(out, "rt") as fh:
            done = {json.loads(line)["id"] for line in fh}

    import random

    recs = [r for r in iter_records(DATA / "lpsco" / "lpsco.jsonl.gz") if r["id"] not in done]
    ends = [r for r in recs if r["x"] in (0.0, 1.0)]
    doped = [r for r in recs if r["x"] not in (0.0, 1.0)]
    # End members first (every formation energy depends on them), then a fixed random order,
    # so a run stopped early still covers all compositions and disorder levels evenly.
    random.Random(0).shuffle(doped)
    recs = doped[: args.benchmark] if args.benchmark else ends + doped
    print(
        f"{args.model}: {len(done)} done, {len(recs)} to relax ({optimizer}, fmax={fmax}, max_steps={max_steps})"
    )

    t_start = time.time()
    for k, r in enumerate(recs, 1):
        t0 = time.time()
        res = relax_one(AseAtomsAdaptor.get_atoms(r["structure"]), calc, fmax, max_steps, optimizer)
        res.update(id=r["id"], seconds=round(time.time() - t0, 1), fmax=fmax, optimizer=optimizer)
        if not args.benchmark:
            with gzip.open(out, "at") as fh:  # append one line per structure: crash-safe
                fh.write(json.dumps(res) + "\n")
        eta = (time.time() - t_start) / k * (len(recs) - k) / 3600
        print(f"[{k}/{len(recs)}] {r['id']:45s} {res['steps']:3d} steps "
              f"{'ok ' if res['converged'] else 'NC '} {res['seconds']:6.1f}s  "
              f"E={res['e_relaxed']:.4f} eV  ETA {eta:.1f} h")  # fmt: skip


if __name__ == "__main__":
    main()
