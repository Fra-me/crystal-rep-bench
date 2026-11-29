"""Module 2: train structure<->text alignment for every (structure rep, text variant, split, seed).

    python scripts/train_align.py                 # full grid in configs/align.yaml (resumable)
    python scripts/train_align.py --quick         # 1 seed, random split only

Writes results/align.csv (one row per run) and, for the configured seed,
results/align_models/<struct>__<variant>__<split>.pt (heads + standardisers) for the demo.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from crystalrep.align import (
    AlignConfig,
    Standardizer,
    project,
    retrieval_metrics,
    split_indices,
    train_alignment,
)
from crystalrep.config import RESULTS, load_yaml
from crystalrep.features import load_features, load_task, load_text_features
from crystalrep.splits import cluster_labels

KEY = ["struct", "pooling", "variant", "split", "seed"]


def _done(path):
    if not path.exists():
        return set()
    with open(path) as fh:
        return {tuple(r[k] for k in KEY) for r in csv.DictReader(fh)}


def main() -> None:
    cfg = load_yaml("align.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    splits = ["random"] if args.quick else cfg["splits"]
    seeds = cfg["seeds"][:1] if args.quick else cfg["seeds"]

    import torch

    torch.set_num_threads(max(1, torch.get_num_threads()))
    task = cfg["task"]
    data = load_task(task)
    row_of = {i: k for k, i in enumerate(data.ids.tolist())}

    # Cluster labels for the "cluster" split, defined once on the structure side.
    groups_all = cluster_labels(load_features("soap_geom+magpie", task, "mean_std"), seed=0)

    out_csv = RESULTS / "align.csv"
    models_dir = RESULTS / "align_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    done = _done(out_csv)
    tcfg = AlignConfig(**cfg["train"])

    for variant in cfg["text_variants"]:
        t_ids, Xt_all, t_meta = load_text_features(task, variant, cfg.get("text_model"))
        rows = np.array([row_of[i] for i in t_ids.tolist()])  # structures that have a text
        groups = groups_all[rows]
        for rep in cfg["structure_reps"]:
            Xs_all = load_features(rep["name"], task, rep["pooling"])[rows]
            for split in splits:
                for seed in seeds:
                    key = (rep["name"], rep["pooling"], variant, split, str(seed))
                    if key in done:
                        continue
                    t0 = time.time()
                    tr, va, te = split_indices(len(rows), split, seed, groups)
                    ss, ts = Standardizer().fit(Xs_all[tr]), Standardizer().fit(Xt_all[tr])
                    model, info = train_alignment(
                        ss.transform(Xs_all[tr]), ts.transform(Xt_all[tr]),
                        ss.transform(Xs_all[va]), ts.transform(Xt_all[va]),
                        tcfg, seed,
                    )  # fmt: skip
                    Zs, Zt = project(model, ss.transform(Xs_all[te]), ts.transform(Xt_all[te]))
                    m = retrieval_metrics(Zs, Zt, **cfg["retrieval"], seed=seed)
                    row = {
                        "struct": rep["name"], "pooling": rep["pooling"], "variant": variant,
                        "split": split, "seed": seed, "n_train": len(tr), "n_test": len(te),
                        **info, "temperature": float(1 / model.logit_scale.detach().exp()),
                        **{k: round(v, 5) for k, v in m.items()},
                        "seconds": round(time.time() - t0, 1),
                    }  # fmt: skip
                    new = not out_csv.exists()
                    with open(out_csv, "a", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(row))
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    done.add(key)
                    if seed == cfg["save_models_for_seed"]:
                        torch.save(
                            {
                                "state_dict": model.state_dict(),
                                "config": cfg["train"],
                                "struct": rep,
                                "variant": variant,
                                "split": split,
                                "struct_scaler": ss.state(),
                                "text_scaler": ts.state(),
                                "test_ids": t_ids[te].tolist(),
                                "text_encoder": {k: t_meta[k] for k in ("encoder", "max_length")},
                                "dims": (Xs_all.shape[1], Xt_all.shape[1]),
                            },  # fmt: skip
                            models_dir / f"{rep['name']}__{variant}__{split}.pt",
                        )
                    print(
                        f"{rep['name']:20s} {variant:13s} {split:7s} seed={seed}  "
                        f"t2s R@1={m['t2s_R@1']:.3f} R@10={m['t2s_R@10']:.3f} "
                        f"MRR={m['t2s_MRR']:.3f}  (chance R@1={m['chance_R@1']:.3f}, "
                        f"{info['epochs']} ep, {row['seconds']}s)"
                    )


if __name__ == "__main__":
    main()
