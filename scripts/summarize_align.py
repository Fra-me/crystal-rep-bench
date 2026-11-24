"""Module 1 headline table from results/align.csv.  [analysis env]

Rows: structure representation. Columns: text variant. Cells: text->structure Recall@1
(mean ± std over seeds) on a fixed pool, plus the drop when chemistry is masked.
"""

from __future__ import annotations

import argparse

import pandas as pd

from crystalrep.config import RESULTS

VARIANTS = ["full", "masked", "masked_proto"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="t2s_R@1")
    args = ap.parse_args()
    df = pd.read_csv(RESULTS / "align.csv")
    df["rep"] = df["struct"] + " [" + df["pooling"] + "]"
    chance = df["chance_R@1"].iloc[0]
    pd.set_option("display.width", 220)

    for split in [s for s in ["random", "cluster"] if s in set(df.split)]:
        d = df[df.split == split]
        g = d.groupby(["rep", "variant"])[args.metric].agg(["mean", "std", "count"]).reset_index()
        cell = g.apply(
            lambda r: f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f}", axis=1
        )
        tab = g.assign(cell=cell).pivot(index="rep", columns="variant", values="cell")
        tab = tab[[v for v in VARIANTS if v in tab.columns]]
        means = g.pivot(index="rep", columns="variant", values="mean")
        if {"full", "masked"} <= set(means.columns):
            tab["kept after masking chemistry"] = (means["masked"] / means["full"]).map(
                "{:.0%}".format
            )
        if {"masked", "masked_proto"} <= set(means.columns):
            tab["kept after also masking prototype"] = (means["masked_proto"] / means["full"]).map(
                "{:.0%}".format
            )
        tab = tab.loc[means["full"].sort_values(ascending=False).index] if "full" in means else tab
        print(f"\n### {args.metric}, {split} split (chance = {chance:.3f})\n")
        print(tab.to_string())


if __name__ == "__main__":
    main()
