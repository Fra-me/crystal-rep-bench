"""Module 3b analysis: does each MLIP reproduce the DFT physics of O-doped Li6PS5Cl?  [analysis env]

    python scripts/analyze_lpsco.py

For every (model, disorder level), with formation energies computed from that model's OWN
relaxed end members (absolute MLIP and DFT energies are not comparable; relative ones are):

  hull      stable compositions (lower convex hull vertices) vs the DFT ones
  site      pairwise site-preference accuracy: for two configurations at the same x whose
            fraction of O on 16e differs, does the model order them like DFT?
  rank      Spearman rho of formation energies within each composition (>= 3 configs), averaged,
            and top-1: does the model find the DFT ground state of each composition?
  MAE       |Ef_model - Ef_DFT| in meV/f.u., all configurations and the low-energy ones
  zero-shot the same metrics from single-point energies of the *unrelaxed* POSCARs

Writes results/lpsco/summary.csv and results/lpsco/configs.csv (git-ignored: DFT data).
"""

from __future__ import annotations

import gzip
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from crystalrep.config import DATA, RESULTS, load_yaml
from crystalrep.io import iter_records
from crystalrep.lpsco import formation_energies, lower_hull

LOW_E = 200.0  # meV/f.u. above the lowest DFT configuration at the same x: "relevant" configs


def _load_dft() -> pd.DataFrame:
    rows = []
    for r in iter_records(DATA / "lpsco" / "lpsco.jsonl.gz", with_structure=False):
        n_o = round(r["x"] * 40)
        f16 = r["site_counts"].get("16e", 0) / n_o if n_o and r["site_counts"] else np.nan
        rows.append({"id": r["id"], "disorder": r["disorder"], "x": r["x"], "sites": r["sites"],
                     "e_dft": r["energy_dft"], "frac_16e": f16})  # fmt: skip
    return pd.DataFrame(rows)


def _load_model(name: str, relax: dict) -> pd.DataFrame | None:
    path = RESULTS / "lpsco" / f"{name}__{relax['optimizer']}__fmax{relax['fmax']:g}.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as fh:
        return pd.DataFrame([json.loads(line) for line in fh])


def _ef(df: pd.DataFrame, col: str) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("disorder"):
        ends = g.set_index("x")[col]
        if 0.0 in ends.index and 1.0 in ends.index:
            out[g.index] = formation_energies(g.x.values, g[col].values, ends[0.0], ends[1.0])
    return out


def _metrics(g: pd.DataFrame, col: str) -> dict:
    doped = g[(g.x > 0) & (g.x < 1)]
    hx_d, _ = lower_hull(g.x.values, g.ef_dft.values)
    hx_m, _ = lower_hull(g.x.values, g[col].values)
    rhos, top1, pairs_ok, pairs_n = [], [], 0, 0
    for _, c in doped.groupby("x"):
        if len(c) >= 3:
            rhos.append(spearmanr(c.ef_dft, c[col]).statistic)
        if len(c) >= 2:
            top1.append(c.ef_dft.idxmin() == c[col].idxmin())
        for i, j in combinations(c.index, 2):  # site preference: pairs with different 16e share
            if abs(c.frac_16e[i] - c.frac_16e[j]) > 1e-9:
                pairs_n += 1
                pairs_ok += np.sign(c.ef_dft[i] - c.ef_dft[j]) == np.sign(c[col][i] - c[col][j])
    low = doped.ef_dft - doped.groupby("x").ef_dft.transform("min") <= LOW_E
    err = (doped[col] - doped.ef_dft).abs()
    return {
        "n": len(doped),
        "hull_dft": " ".join(f"{v:g}" for v in hx_d),
        "hull_model": " ".join(f"{v:g}" for v in hx_m),
        "hull_match": set(np.round(hx_d, 4)) == set(np.round(hx_m, 4)),
        "site_pair_acc": pairs_ok / pairs_n if pairs_n else np.nan,
        "rank_rho": float(np.nanmean(rhos)) if rhos else np.nan,
        "top1": float(np.mean(top1)) if top1 else np.nan,
        "MAE_all": float(err.mean()),
        "MAE_low": float(err[low].mean()),
        "rho_all": spearmanr(doped.ef_dft, doped[col]).statistic,
    }


def main() -> None:
    cfg = load_yaml("lpsco.yaml")
    dft = _load_dft()
    dft["ef_dft"] = _ef(dft, "e_dft")
    out_rows, merged_all = [], []
    for name in cfg["models"]:
        res = _load_model(name, cfg["relax"])
        if res is None:
            print(f"(no results for {name} yet)")
            continue
        df = dft.merge(res, on="id", how="inner")
        df["ef_relaxed"] = _ef(df, "e_relaxed")
        df["ef_initial"] = _ef(df, "e_initial")
        merged_all.append(df.assign(model=name))
        for disorder, g in df.groupby("disorder"):
            for mode, col in [("relaxed", "ef_relaxed"), ("zero-shot", "ef_initial")]:
                if g[col].isna().all():
                    continue
                out_rows.append({"model": name, "disorder": disorder, "mode": mode,
                                 "converged": g.converged.mean(), **_metrics(g, col)})  # fmt: skip
    if not out_rows:
        raise SystemExit("No model results found in results/lpsco/")
    summary = pd.DataFrame(out_rows)
    (RESULTS / "lpsco").mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "lpsco" / "summary.csv", index=False)
    pd.concat(merged_all).to_csv(RESULTS / "lpsco" / "configs.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    pd.options.display.float_format = "{:.3f}".format
    for mode in ["relaxed", "zero-shot"]:
        print(f"\n### {mode}\n")
        print(summary[summary["mode"] == mode].drop(columns="mode").to_string(index=False))


if __name__ == "__main__":
    main()
