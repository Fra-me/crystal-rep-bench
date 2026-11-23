"""Probes: small supervised models on top of frozen representations.

ridge : linear probe (RidgeCV, alpha chosen by efficient leave-one-out on the train fold).
        "How much of the property is *linearly* readable from the representation?"
mlp   : 2-layer MLP. "How much is readable at all, with a little non-linearity?"
dummy : predicts the training median (the best constant under MAE). Every number must be
        read relative to this.
All probes standardise features inside the pipeline (fit on train folds only) and then clip
standardised values to +-CLIP. Without the clip, a feature that is near-constant in the
training fold but not in a held-out cluster explodes after scaling and a linear probe
extrapolates without bound (observed with Magpie under leave-cluster-out splits).
Heavy-tailed targets can be fit in log space (`target_transform="log"`); predictions are
clipped to the range of log-targets seen in training and mapped back, so every reported
error is in the task's original units. The clip matters: on a 636-sample task an MLP
occasionally predicts far outside the training range in log space, and exp() turns that
into errors of thousands of meV/atom.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .splits import Split

ALPHAS = np.logspace(-3, 5, 17)
CLIP = 10.0
PROBE_VERSION = 3  # bump whenever probe definitions change; results/ must then be recomputed


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit `model` on log(y); predict exp(clip(f(X), [min, max] of training log y))."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        z = np.log(y)
        self.lo_, self.hi_ = float(z.min()), float(z.max())
        self.model_ = clone(self.model).fit(X, z)
        return self

    def predict(self, X):
        return np.exp(np.clip(self.model_.predict(X), self.lo_, self.hi_))


def _clip(X):
    return np.clip(X, -CLIP, CLIP)


def _scaler():
    return [StandardScaler(), FunctionTransformer(_clip)]


def make_probe(kind: str, seed: int = 0, target_transform: str | None = None):
    if kind == "dummy":
        return DummyRegressor(strategy="median")
    if kind == "ridge":
        model = make_pipeline(*_scaler(), RidgeCV(alphas=ALPHAS))
    elif kind == "mlp":
        model = make_pipeline(
            *_scaler(),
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
    else:
        raise ValueError(f"unknown probe {kind!r}")
    if target_transform == "log":
        return LogTargetRegressor(model)
    if target_transform is not None:
        raise ValueError(f"unknown target_transform {target_transform!r}")
    return model


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def cross_validate(
    probe: str,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[Split],
    seed: int = 0,
    target_transform: str | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions (every sample predicted exactly once) and per-fold MAEs."""
    oof = np.full(len(y), np.nan)
    fold_mae = []
    for tr, te in splits:
        model = make_probe(probe, seed, target_transform).fit(X[tr], y[tr])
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
    target_transform: str | None = None,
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
            model = make_probe(probe, seed + r, target_transform).fit(X[tr], y[tr])
            rows.append({"repeat": r, "n_train": n, "mae": mae(y[te], model.predict(X[te]))})
    return rows
