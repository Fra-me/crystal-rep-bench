"""Probes: small supervised models on top of frozen representations.

ridge : linear probe (RidgeCV, alpha chosen by efficient leave-one-out on the train fold).
        "How much of the property is *linearly* readable from the representation?"
mlp   : 2-layer MLP. "How much is readable at all, with a little non-linearity?"
dummy : predicts the training mean. Every number must be read relative to this.
All probes standardise features inside the pipeline, so scaling is fit on train folds only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .splits import Split

ALPHAS = np.logspace(-3, 5, 17)


def make_probe(kind: str, seed: int = 0):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(256, 128),
                alpha=1e-3,
                learning_rate_init=1e-3,
                batch_size=256,
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=seed,
            ),
        )
    if kind == "dummy":
        return DummyRegressor(strategy="mean")
    raise ValueError(f"unknown probe {kind!r}")


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def cross_validate(
    probe: str, X: np.ndarray, y: np.ndarray, splits: list[Split], seed: int = 0
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions (every sample predicted exactly once) and per-fold MAEs."""
    oof = np.full(len(y), np.nan)
    fold_mae = []
    for tr, te in splits:
        model = make_probe(probe, seed).fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
        fold_mae.append(mae(y[te], oof[te]))
    if np.isnan(oof).any():
        raise RuntimeError("splits do not cover every sample exactly once")
    return oof, fold_mae


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = mae,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of `metric` over samples."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    stats = np.array([metric(y[i], p[i]) for i in idx])
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def paired_bootstrap_diff(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Is A better than B on the *same* samples?

    Resamples sample indices once per replicate and evaluates both models on that same
    resample, so per-sample difficulty cancels. Two separately-computed CIs that overlap say
    nothing about whether A beats B; this does.
    Returns MAE_B - MAE_A (positive = A better), its CI, the relative difference, and the
    fraction of replicates in which A is better.
    """
    rng = np.random.default_rng(seed)
    err_a, err_b = np.abs(y - p_a), np.abs(y - p_b)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = err_b[idx].mean(axis=1) - err_a[idx].mean(axis=1)
    a = (1 - level) / 2
    d = float(err_b.mean() - err_a.mean())
    return {
        "delta": d,
        "lo": float(np.quantile(diffs, a)),
        "hi": float(np.quantile(diffs, 1 - a)),
        "rel": d / float(err_b.mean()),
        "frac_a_better": float((diffs > 0).mean()),
    }


def learning_curve(
    probe: str,
    X: np.ndarray,
    y: np.ndarray,
    sizes: list[int],
    test_frac: float = 0.2,
    repeats: int = 3,
    seed: int = 0,
) -> list[dict]:
    """MAE on a fixed held-out set vs number of training samples (nested random subsets)."""
    rows = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        perm = rng.permutation(len(y))
        n_test = int(round(test_frac * len(y)))
        te, pool = perm[:n_test], perm[n_test:]
        for n in sizes:
            if n > len(pool):
                continue
            tr = pool[:n]
            model = make_probe(probe, seed + r).fit(X[tr], y[tr])
            rows.append({"repeat": r, "n_train": n, "mae": mae(y[te], model.predict(X[te]))})
    return rows
