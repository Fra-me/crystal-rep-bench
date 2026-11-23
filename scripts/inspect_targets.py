"""Target distributions, and where the error mass sits.  [analysis env]

    python scripts/inspect_targets.py
    python scripts/inspect_targets.py --task dielectric --reps orb_v3_direct_omat:mean_std magpie:mean

Part 1: per-task quantiles / skew of the targets (heavy tails make MAE comparisons fragile).
Part 2: for one task, the share of total absolute error coming from the top-5% targets,
        for ridge vs MLP. If an MLP loses to ridge mainly on the tail, that is the reason.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from crystalrep.config import RESULTS, data_config
from crystalrep.data.matbench import processed_path
from crystalrep.features import load_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="dielectric")
    ap.add_argument("--reps", nargs="+",
                    default=["orb_v3_direct_omat:mean_std", "mace_mp_small:mean_std", "magpie:mean"])  # fmt: skip
    args = ap.parse_args()

    rows = []
    for t in data_config()["tasks"]:
        if not processed_path(t).exists():
            continue
        y = load_task(t).y
        q = np.quantile(y, [0, 0.05, 0.5, 0.95, 0.99, 1])
        skew = float(((y - y.mean()) ** 3).mean() / y.std() ** 3)
        rows.append([t, len(y), *q, skew])
    cols = ["task", "n", "min", "p5", "median", "p95", "p99", "max", "skew"]
    pd.set_option("display.width", 200)
    print("### Target distributions\n")
    print(pd.DataFrame(rows, columns=cols).round(3).to_string(index=False))

    print(f"\n### {args.task}: error share from the top-5% targets (random split)\n")
    out = []
    for key in args.reps:
        rep, pooling = key.split(":")
        for probe in ["ridge", "mlp"]:
            path = RESULTS / "oof" / f"{args.task}__{rep}__{pooling}__{probe}__random.npz"
            if not path.exists():
                continue
            with np.load(path) as f:
                y, p = f["y"], f["pred"]
            err = np.abs(y - p)
            tail = y >= np.quantile(y, 0.95)
            out.append({
                "rep": key, "probe": probe, "MAE": err.mean(),
                "MAE_bulk(95%)": err[~tail].mean(), "MAE_tail(5%)": err[tail].mean(),
                "tail share of error": err[tail].sum() / err.sum(),
            })  # fmt: skip
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
