"""Print the headline tables from results/probes.csv.  [analysis env]

    python scripts/summarize_probes.py            # ridge
    python scripts/summarize_probes.py --probe mlp

Tables
  1. Skill on the random split: 1 - MAE / MAE(dummy). 0 = no better than predicting the mean,
     1 = perfect. Unitless, so tasks with different units can be compared side by side.
  2. Split penalty: MAE(grouped split) / MAE(random) - 1, i.e. how much worse each
     representation gets when test materials are genuinely new. Large = random split flatters.
  3. Mean skill per split with ranks: do conclusions depend on how the split was built?
"""

from __future__ import annotations

import argparse

import pandas as pd

from crystalrep.results import read_probes

SPLIT_ORDER = ["random", "chemsys", "cluster_classical", "cluster_orb", "cluster_mace"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="ridge")
    ap.add_argument("--detail", action="store_true", help="per-task split penalties")
    args = ap.parse_args()

    df = read_probes()
    df["rep_label"] = df["rep"] + " [" + df["pooling"] + "]"
    dummy = df[df.probe == "dummy"].set_index(["task", "split"])["mae"]
    sel = df[df.probe == args.probe].copy()
    sel["skill"] = 1 - sel["mae"] / sel.set_index(["task", "split"]).index.map(dummy).values

    pd.set_option("display.width", 200)
    pd.options.display.float_format = "{:.3f}".format
    rnd = sel[sel.split == "random"].pivot(index="rep_label", columns="task", values="skill")
    rnd["mean"] = rnd.mean(axis=1)
    print(f"\n### Skill, random split ({args.probe}) — higher is better\n")
    print(rnd.sort_values("mean", ascending=False).to_string())

    splits = [s for s in SPLIT_ORDER if s in set(sel.split)]
    if len(splits) > 1:
        piv = sel.pivot_table(index=["rep_label", "task"], columns="split", values="mae")
        pen = pd.DataFrame(
            {s: (piv[s] / piv["random"] - 1).groupby("rep_label").mean() for s in splits[1:]}
        )
        print(f"\n### Split penalty, mean over tasks ({args.probe}): MAE_split/MAE_random - 1\n")
        print(pen.sort_values(splits[-1]).to_string())

        skill = sel.pivot_table(index="rep_label", columns="split", values="skill")[splits]
        skill = skill.sort_values("random", ascending=False)
        ranks = skill.rank(ascending=False).astype(int)
        cells = skill.map(lambda v: f"{v:.3f}") + " (" + ranks.astype(str) + ")"
        print("\n### Mean skill per split (rank) — does the ranking survive harder splits?\n")
        print(cells.to_string())

        if args.detail:
            for s in splits[1:]:
                t = (piv[s] / piv["random"] - 1).unstack("task")
                print(f"\n### Penalty {s} vs random, per task\n")
                print(t.to_string())

    print("\n### Raw MAE with 95% bootstrap CI, random split\n")
    r = sel[sel.split == "random"].copy()
    r["MAE [CI]"] = r.apply(lambda x: f"{x.mae:.3f} [{x.ci_lo:.3f}, {x.ci_hi:.3f}]", axis=1)
    print(r.pivot(index="rep_label", columns="task", values="MAE [CI]").to_string())


if __name__ == "__main__":
    main()
