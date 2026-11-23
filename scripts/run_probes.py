"""Module 2: probe every representation on every task and split.  [analysis env]

    python scripts/run_probes.py                         # everything in configs/probes.yaml
    python scripts/run_probes.py --tasks jdft2d phonons  # subset
    python scripts/run_probes.py --skip-mlp              # ridge only (fast first pass)

Writes (resumable: finished rows are skipped on rerun)
    results/probes.csv            one row per (task, representation, pooling, probe, split)
    results/learning_curves.csv   MAE vs training-set size, random split
    results/oof/*.npz             out-of-fold predictions, for parity plots
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from crystalrep.config import RESULTS, data_config, load_yaml
from crystalrep.features import load_features, load_task
from crystalrep.probes import PROBE_VERSION, bootstrap_ci, cross_validate, learning_curve, mae
from crystalrep.results import check_version, migrate_results
from crystalrep.splits import make_splits

PROBE_FIELDS = [
    "task", "rep", "pooling", "probe", "split", "n", "dim",
    "mae", "ci_lo", "ci_hi", "fold_mae_mean", "fold_mae_std", "seconds",
]  # fmt: skip
LC_FIELDS = ["task", "rep", "pooling", "probe", "repeat", "n_train", "mae"]


def _done(path, keys):
    if not path.exists():
        return set()
    with open(path) as fh:
        return {tuple(row[k] for k in keys) for row in csv.DictReader(fh)}


def _append(path, fields, row):
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    # MLP early stopping routinely ends before "convergence"; that is intended, not an error.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    cfg = load_yaml("probes.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(data_config()["tasks"]))
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--skip-lc", action="store_true", help="skip learning curves")
    args = ap.parse_args()

    check_version(PROBE_VERSION)
    (RESULTS / "oof").mkdir(exist_ok=True)
    migrate_results()
    probes_csv, lc_csv = RESULTS / "probes.csv", RESULTS / "learning_curves.csv"
    done = _done(probes_csv, ["task", "rep", "pooling", "probe", "split"])
    done_lc = _done(lc_csv, ["task", "rep", "pooling"])
    seed, k = cfg["seed"], cfg["n_splits"]

    tasks_cfg = data_config()["tasks"]
    for task in args.tasks:
        data = load_task(task)
        tt = tasks_cfg[task].get("target_transform")
        splits = {}
        for s, spec in cfg["splits"].items():
            space = spec.get("space")
            splits[s] = make_splits(
                spec["kind"],
                len(data.y),
                chemsys=data.chemsys,
                cluster_features=(
                    load_features(space["name"], task, space["pooling"]) if space else None
                ),
                n_splits=k,
                seed=seed,
            )
        print(f"\n=== {task}: n={len(data.y)}  target_transform={tt} ===")

        for rep in cfg["representations"]:
            name, pooling = rep["name"], rep["pooling"]
            X = load_features(name, task, pooling)
            for probe, probe_splits in cfg["probes"].items():
                if name == "dummy" and probe != "ridge":
                    continue  # the mean predictor needs only one row per split
                if probe == "mlp" and args.skip_mlp:
                    continue
                p_kind = "dummy" if name == "dummy" else probe
                for split in probe_splits:
                    key = (task, name, pooling, p_kind, split)
                    if key in done:
                        continue
                    t0 = time.time()
                    oof, folds = cross_validate(p_kind, X, data.y, splits[split], seed, tt)
                    lo, hi = bootstrap_ci(data.y, oof, seed=seed)
                    row = {
                        "task": task,
                        "rep": name,
                        "pooling": pooling,
                        "probe": p_kind,
                        "split": split,
                        "n": len(data.y),
                        "dim": X.shape[1],
                        "mae": round(mae(data.y, oof), 6),
                        "ci_lo": round(lo, 6),
                        "ci_hi": round(hi, 6),
                        "fold_mae_mean": round(float(np.mean(folds)), 6),
                        "fold_mae_std": round(float(np.std(folds)), 6),
                        "seconds": round(time.time() - t0, 1),
                    }
                    _append(probes_csv, PROBE_FIELDS, row)
                    done.add(key)
                    np.savez_compressed(
                        RESULTS / "oof" / f"{task}__{name}__{pooling}__{p_kind}__{split}.npz",
                        ids=data.ids, y=data.y, pred=oof,
                    )  # fmt: skip
                    print(f"  {name:22s} {pooling:8s} {p_kind:5s} {split:7s} "
                          f"MAE={row['mae']:.4f} [{lo:.4f}, {hi:.4f}]  ({row['seconds']}s)")  # fmt: skip

            lc = cfg["learning_curve"]
            if not args.skip_lc and name != "dummy" and (task, name, pooling) not in done_lc:
                for r in learning_curve(lc["probe"], X, data.y, lc["sizes"],
                                        repeats=lc["repeats"], seed=seed,
                                        target_transform=tt):  # fmt: skip
                    _append(lc_csv, LC_FIELDS,
                            {"task": task, "rep": name, "pooling": pooling,
                             "probe": lc["probe"], **r})  # fmt: skip
                done_lc.add((task, name, pooling))


if __name__ == "__main__":
    main()
