"""Module 2 headline tables from results/align.csv.  [analysis env]

    python scripts/summarize_align.py                 # text->structure Recall@1
    python scripts/summarize_align.py --metric t2s_MRR

Per split: mean ± std over seeds for each (structure rep, text variant), then the fraction of
the full-text score that survives each masking step ("kept"). A representation whose score
survives masking aligns through structure; one whose score vanishes aligned through chemistry.
"""

from __future__ import annotations

import argparse

import pandas as pd

from crystalrep.config import RESULTS

VARIANTS = ["full", "masked", "masked_proto", "masked_proto_num"]
KEPT = {
    "masked": "kept -chem",
    "masked_proto": "kept -chem-proto",
    "masked_proto_num": "kept -chem-proto-num",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="t2s_R@1")
    args = ap.parse_args()
    df = pd.read_csv(RESULTS / "align.csv")
    df["rep"] = df["struct"] + " [" + df["pooling"] + "]"
    pd.set_option("display.width", 250)

    for split in [s for s in ["random", "cluster"] if s in set(df.split)]:
        d = df[df.split == split]
        g = d.groupby(["rep", "variant"])[args.metric].agg(["mean", "std"]).reset_index()
        g["std"] = g["std"].fillna(0.0)
        g["cell"] = g["mean"].map("{:.3f}".format) + " ± " + g["std"].map("{:.3f}".format)
        variants = [v for v in VARIANTS if v in set(g.variant)]
        tab = g.pivot(index="rep", columns="variant", values="cell")[variants]
        means = g.pivot(index="rep", columns="variant", values="mean")[variants]
        if "full" in means:
            for v, label in KEPT.items():
                if v in means:
                    tab[label] = (means[v] / means["full"]).map("{:.0%}".format)
            tab = tab.loc[means["full"].sort_values(ascending=False).index]
        chance = d["chance_R@1"].iloc[0]
        print(f"\n### {args.metric}, {split} split (chance R@1 = {chance:.4f})\n")
        print(tab.to_string())


if __name__ == "__main__":
    main()
