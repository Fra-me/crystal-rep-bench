"""Paired comparisons between representations, from saved out-of-fold predictions.  [analysis env]

    python scripts/compare_reps.py                                  # best vs every other, ridge, random
    python scripts/compare_reps.py --split cluster_orb --probe ridge
    python scripts/compare_reps.py --a orb_v3_direct_omat:mean_std --b mace_mp_small:mean_std

For each task: delta = MAE(B) - MAE(A) with a 95% paired-bootstrap CI. "sig" marks
comparisons whose CI excludes zero. A defaults to the representation with the highest
mean skill on that split/probe.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from crystalrep.config import RESULTS
from crystalrep.probes import paired_bootstrap_diff
from crystalrep.results import read_probes


def _oof(task, rep, pooling, probe, split):
    with np.load(RESULTS / "oof" / f"{task}__{rep}__{pooling}__{probe}__{split}.npz") as f:
        return f["y"], f["pred"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="ridge")
    ap.add_argument("--split", default="random")
    ap.add_argument("--a", help="rep:pooling (default: best mean skill)")
    ap.add_argument("--b", help="rep:pooling (default: every other representation)")
    args = ap.parse_args()

    df = read_probes()
    df = df[(df.split == args.split) & (df.probe.isin([args.probe, "dummy"]))]
    dummy = df[df.probe == "dummy"].set_index("task")["mae"]
    reps = df[df.probe == args.probe].copy()
    reps["skill"] = 1 - reps["mae"] / reps["task"].map(dummy)
    reps["key"] = reps["rep"] + ":" + reps["pooling"]

    a = args.a or reps.groupby("key")["skill"].mean().idxmax()
    others = [args.b] if args.b else sorted(set(reps["key"]) - {a})
    tasks = sorted(reps["task"].unique())
    print(f"A = {a}   probe={args.probe}   split={args.split}")
    print("cells: relative MAE gain of A over B, [95% CI], * = CI excludes 0\n")

    rows = {}
    for b in others:
        row = {}
        for task in tasks:
            y, pa = _oof(task, *a.split(":"), args.probe, args.split)
            _, pb = _oof(task, *b.split(":"), args.probe, args.split)
            r = paired_bootstrap_diff(y, pa, pb)
            mb = float(np.mean(np.abs(y - pb)))
            sig = "*" if (r["lo"] > 0 or r["hi"] < 0) else " "
            row[task] = f"{r['rel']:+.1%} [{r['lo'] / mb:+.1%},{r['hi'] / mb:+.1%}]{sig}"
        rows[b] = row
    pd.set_option("display.width", 250, "display.max_colwidth", 40)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
