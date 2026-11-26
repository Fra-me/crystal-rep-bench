"""Relax every LPSCO configuration with one MLIP (positions + cell, like ISIF=3). Resumable.

Run from the model's own environment (configs/lpsco.yaml -> models -> env):

    envs/.venv-mace/bin/python   scripts/relax_lpsco.py --model mace_mp_small --benchmark 3
    envs/.venv-chgnet/bin/python scripts/relax_lpsco.py --model chgnet --threads 3
    envs/.venv-orb/bin/python    scripts/relax_lpsco.py --model orb_v3_cons_omat --threads 3

Per structure it records the single-point energy of the *initial* POSCAR (zero-shot, no
relaxation) and the relaxed energy, steps, convergence and volume change.
Output: results/lpsco/<model>__<optimizer>__fmax<fmax>.jsonl.gz  (settings in the name)

    --benchmark N --fmax 0.02   relax N random doped structures, print energies, write nothing
    --redo-nonconverged --max-steps 3000 [--only-ends]
                                rerun structures whose latest record did not converge; the new
                                record is appended and supersedes the old one in the analysis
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
    ap.add_argument("--redo-nonconverged", action="store_true")
    ap.add_argument("--only-ends", action="store_true", help="with --redo-nonconverged: x=0/1 only")
    ap.add_argument("--ids", default=None, help="comma-separated structure ids (diagnostics)")
    ap.add_argument("--diag", action="store_true",
                    help="save final structures to results/lpsco/diag/<model>/, write no results")  # fmt: skip
    ap.add_argument("--max-neighbors", type=int, default=None, help="Orb only: override 120")
    args = ap.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    m = cfg["models"][args.model]
    params = dict(m["params"])
    if args.max_neighbors:
        params["max_num_neighbors"] = args.max_neighbors
    calc = build_calculator(m["kind"], params)
    fmax = args.fmax or cfg["relax"]["fmax"]
    max_steps = args.max_steps or cfg["relax"]["max_steps"]
    optimizer = args.optimizer or cfg["relax"]["optimizer"]

    out = RESULTS / "lpsco" / f"{args.model}__{optimizer}__fmax{fmax:g}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    done, latest = set(), {}
    if out.exists() and not args.benchmark:
        with gzip.open(out, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                latest[rec["id"]] = rec  # later lines supersede earlier ones
        done = set(latest)
        if args.redo_nonconverged:
            done = {i for i, rec in latest.items() if rec["converged"]}

    import random

    recs = [r for r in iter_records(DATA / "lpsco" / "lpsco.jsonl.gz") if r["id"] not in done]
    if args.ids:
        wanted = set(args.ids.split(","))
        recs = [r for r in iter_records(DATA / "lpsco" / "lpsco.jsonl.gz") if r["id"] in wanted]
    if args.redo_nonconverged and args.only_ends:
        recs = [r for r in recs if r["x"] in (0.0, 1.0)]
    ends = [r for r in recs if r["x"] in (0.0, 1.0)]
    doped = [r for r in recs if r["x"] not in (0.0, 1.0)]
    # End members first (every formation energy depends on them), then a fixed random order,
    # so a run stopped early still covers all compositions and disorder levels evenly.
    random.Random(0).shuffle(doped)
    recs = doped[: args.benchmark] if args.benchmark else ends + doped
    diag_dir = (
        RESULTS
        / "lpsco"
        / "diag"
        / (args.model + (f"_nn{args.max_neighbors}" if args.max_neighbors else ""))
    )
    print(
        f"{args.model}: {len(done)} done, {len(recs)} to relax ({optimizer}, fmax={fmax}, max_steps={max_steps})"
    )

    t_start = time.time()
    for k, r in enumerate(recs, 1):
        t0 = time.time()
        atoms = AseAtomsAdaptor.get_atoms(r["structure"])
        res = relax_one(atoms, calc, fmax, max_steps, optimizer)
        if args.diag:  # keep the final geometry for cross-checks; never touch the results file
            diag_dir.mkdir(parents=True, exist_ok=True)
            s_final = AseAtomsAdaptor.get_structure(atoms)
            (diag_dir / f"{r['id'].replace('/', '__')}.json").write_text(
                json.dumps({**res, "id": r["id"], "structure": s_final.as_dict()}, default=float)
            )
        res.update(id=r["id"], seconds=round(time.time() - t0, 1), fmax=fmax, optimizer=optimizer)
        if not args.benchmark and not args.diag:
            with gzip.open(out, "at") as fh:  # append one line per structure: crash-safe
                fh.write(json.dumps(res) + "\n")
        eta = (time.time() - t_start) / k * (len(recs) - k) / 3600
        print(f"[{k}/{len(recs)}] {r['id']:45s} {res['steps']:3d} steps "
              f"{'ok ' if res['converged'] else 'NC '} {res['seconds']:6.1f}s  "
              f"E={res['e_relaxed']:.4f} eV  ETA {eta:.1f} h")  # fmt: skip


if __name__ == "__main__":
    main()
