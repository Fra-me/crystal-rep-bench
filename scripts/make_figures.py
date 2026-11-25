"""README figures from the result CSVs.  [analysis env]

    python scripts/make_figures.py          # writes results/figures/*.png

fig1_probe_skill_by_split  does the representation ranking survive harder splits? (Module 2)
fig2_learning_curves       data efficiency of each representation (Module 2)
fig3_alignment_masking     what does structure<->text alignment rely on? (Module 1)
The LPSCO figures (Module 3b) are made by analyze_lpsco.py into results/lpsco/ (private data).

Style: one fixed colour per representation across every figure (identity, never rank),
direct labels + distinct markers so identity never depends on colour alone, recessive axes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crystalrep.config import RESULTS  # noqa: E402
from crystalrep.results import read_probes  # noqa: E402

# Validated categorical palette (light surface), fixed order, one colour per entity.
REPS = {  # key: (label, colour, marker)
    "orb_v3_direct_omat [mean_std]": ("Orb v3", "#257de0", "o"),
    "mace_mp_small [mean_std]": ("MACE-MP-0", "#f47230", "s"),
    "chgnet [mean_std]": ("CHGNet", "#00b894", "D"),
    "soap_geom+magpie [mean_std]": ("SOAP + Magpie", "#f2a600", "^"),
    "magpie [mean]": ("Magpie", "#ee7fac", "v"),
    "soap_geom [mean_std]": ("SOAP (geometry)", "#f2a600", "^"),
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OUT = RESULTS / "figures"


def _style(ax, xlabel="", ylabel=""):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _spread(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart so end labels never overlap."""
    order = np.argsort(values)
    out = np.array(values, float)
    for a, b in zip(order[:-1], order[1:], strict=True):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out.tolist()


def fig1(df: pd.DataFrame) -> None:
    splits = [s for s in ["random", "chemsys", "cluster_classical", "cluster_orb", "cluster_mace"]
              if s in set(df.split)]  # fmt: skip
    names = {"random": "random", "chemsys": "chem.\nsystem", "cluster_classical": "cluster\n(SOAP+Magpie)",
             "cluster_orb": "cluster\n(Orb)", "cluster_mace": "cluster\n(MACE)"}  # fmt: skip
    dummy = df[df.probe == "dummy"].set_index(["task", "split"])["mae"]
    d = df[df.probe == "ridge"].copy()
    d["skill"] = 1 - d["mae"] / d.set_index(["task", "split"]).index.map(dummy).values
    d["rep"] = d["rep"] + " [" + d["pooling"] + "]"
    piv = d.pivot_table(index="rep", columns="split", values="skill")[splits]
    keys = [k for k in list(REPS)[:5] if k in piv.index]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(splits))
    ends = _spread([piv.loc[k].iloc[-1] for k in keys], 0.022)
    for k, yl in zip(keys, ends, strict=True):
        label, c, m = REPS[k]
        ax.plot(xs, piv.loc[k].values, color=c, marker=m, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=label)  # fmt: skip
        # direct label at the line end; positions nudged apart so labels never overlap
        ax.annotate(label, (xs[-1], yl), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_xticks(xs, [names[s] for s in splits])
    ax.set_xlim(-0.2, len(splits) - 1 + 0.9)
    _style(ax, ylabel="mean skill over 5 tasks\n(1 − MAE / MAE of median predictor)")
    ax.set_title("Linear-probe skill: does the ranking survive harder splits?", loc="left",
                 color=INK, fontsize=11)  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncols=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_probe_skill_by_split.png", dpi=200)
    plt.close(fig)


def fig2(lc: pd.DataFrame) -> None:
    tasks = [t for t in ["mp_gap", "phonons", "log_gvrh"] if t in set(lc.task)] or sorted(
        set(lc.task)
    )[:3]
    units = {
        "mp_gap": "band gap MAE (eV)",
        "phonons": "phonon peak MAE (cm⁻¹)",
        "log_gvrh": "log₁₀ G MAE",
    }
    lc = lc.assign(rep=lc["rep"] + " [" + lc["pooling"] + "]")
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.0 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks, strict=True):
        g = lc[lc.task == task].groupby(["rep", "n_train"])["mae"].median().reset_index()
        for k in [k for k in list(REPS)[:5] if k in set(g.rep)]:
            label, c, m = REPS[k]
            s = g[g.rep == k]
            ax.plot(s.n_train, s.mae, color=c, marker=m, markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)  # fmt: skip
        ax.set_xscale("log")
        _style(ax, xlabel="training structures", ylabel=units.get(task, "MAE"))
        ax.set_title(task, loc="left", color=INK, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Learning curves (ridge probe, random split, median of 3 repeats)", x=0.01,
                 ha="left", color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "fig2_learning_curves.png", dpi=200)
    plt.close(fig)


def fig3(al: pd.DataFrame) -> None:
    variants = [
        v for v in ["full", "masked", "masked_proto", "masked_proto_num"] if v in set(al.variant)
    ]
    vnames = {"full": "full text", "masked": "− formula\n− elements", "masked_proto": "− prototype",
              "masked_proto_num": "− distances\n− angles"}  # fmt: skip
    keys = {"orb_v3_direct_omat": "orb_v3_direct_omat [mean_std]", "mace_mp_small": "mace_mp_small [mean_std]",
            "magpie": "magpie [mean]", "soap_geom": "soap_geom [mean_std]"}  # fmt: skip
    splits = [s for s in ["random", "cluster"] if s in set(al.split)]
    fig, axes = plt.subplots(
        1, len(splits), figsize=(5.2 * len(splits), 4.0), squeeze=False, sharey=True
    )
    xs = np.arange(len(variants))
    for ax, split in zip(axes[0], splits, strict=True):
        g = al[al.split == split].groupby(["struct", "variant"])["t2s_R@1"].agg(["mean", "std"])
        for struct, key in keys.items():
            if struct not in g.index.get_level_values(0):
                continue
            label, c, m = REPS[key]
            s = g.loc[struct].reindex(variants)
            ax.errorbar(xs, s["mean"], yerr=s["std"].fillna(0), color=c, marker=m, markersize=7,
                        linewidth=2, capsize=3, markeredgecolor="white", markeredgewidth=1.2,
                        label=label)  # fmt: skip
        chance = al["chance_R@1"].iloc[0]
        ax.axhline(chance, color=AXIS, linestyle="--", linewidth=1)
        ax.annotate(f"chance = {chance:.3f}", (xs[0], chance), xytext=(0, 4), textcoords="offset points",
                    ha="left", fontsize=8, color=INK2)  # fmt: skip
        ax.set_xticks(xs, [vnames[v] for v in variants])
        _style(ax, ylabel="text → structure Recall@1" if split == splits[0] else "")
        ax.set_title(f"{split} split (pool of 1,000)", loc="left", color=INK, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Structure ↔ text alignment as chemistry is progressively masked", x=0.01,
                 ha="left", color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "fig3_alignment_masking.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    if (RESULTS / "probes.csv").exists():
        fig1(read_probes())
        made.append("fig1")
    if (RESULTS / "learning_curves.csv").exists():
        fig2(pd.read_csv(RESULTS / "learning_curves.csv"))
        made.append("fig2")
    if (RESULTS / "align.csv").exists():
        fig3(pd.read_csv(RESULTS / "align.csv"))
        made.append("fig3")
    print(f"made {made} -> {OUT}")


if __name__ == "__main__":
    main()
