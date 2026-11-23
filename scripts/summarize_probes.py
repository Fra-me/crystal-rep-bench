"""Print the headline tables from results/probes.csv.  [analysis env]

    python scripts/summarize_probes.py            # ridge
    python scripts/summarize_probes.py --probe mlp

Tables
  1. Skill on the random split: 1 - MAE / MAE(dummy). 0 = no better than predicting the mean,
     1 = perfect. Unitless, so tasks with different units can be compared side by side.
  2. Split penalty: MAE(grouped split) / MAE(random) - 1, i.e. how much worse each
     representation gets when test materials are genuinely new. Large = random split flatters.
"""

from __future__ import annotations

import argparse

import pandas as pd

from crystalrep.config import RESULTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="ridge")
    args = ap.parse_args()

    df = pd.read_csv(RESULTS / "probes.csv")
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

    piv = sel.pivot_table(index=["rep_label", "task"], columns="split", values="mae")
    for s in [c for c in piv.columns if c != "random"]:
        pen = (piv[s] / piv["random"] - 1).unstack("task")
        pen["mean"] = pen.mean(axis=1)
        print(f"\n### Penalty {s} vs random ({args.probe}): MAE_{s}/MAE_random - 1\n")
        print(pen.sort_values("mean").to_string())

    print("\n### Raw MAE with 95% bootstrap CI, random split\n")
    r = sel[sel.split == "random"].copy()
    r["MAE [CI]"] = r.apply(lambda x: f"{x.mae:.3f} [{x.ci_lo:.3f}, {x.ci_hi:.3f}]", axis=1)
    print(r.pivot(index="rep_label", columns="task", values="MAE [CI]").to_string())


if __name__ == "__main__":
    main()
