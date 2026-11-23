import numpy as np
import pytest

from crystalrep.probes import bootstrap_ci, cross_validate, learning_curve, mae
from crystalrep.splits import make_splits


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 10))
    y = X @ rng.normal(size=10) + 0.1 * rng.normal(size=300)
    chemsys = np.array([f"A-{i % 30}" for i in range(300)])
    return X, y, chemsys


def _check_partition(splits, n):
    seen = np.concatenate([te for _, te in splits])
    assert sorted(seen.tolist()) == list(range(n))  # every sample tested exactly once
    for tr, te in splits:
        assert not set(tr) & set(te)


@pytest.mark.parametrize("kind", ["random", "chemsys", "cluster"])
def test_splits_partition(toy, kind):
    X, _, chemsys = toy
    splits = make_splits(kind, len(X), chemsys=chemsys, cluster_features=X, n_splits=5)
    assert len(splits) == 5
    _check_partition(splits, len(X))


def test_chemsys_split_has_no_shared_systems(toy):
    X, _, chemsys = toy
    for tr, te in make_splits("chemsys", len(X), chemsys=chemsys):
        assert not set(chemsys[tr]) & set(chemsys[te])


def test_ridge_beats_dummy_on_linear_data(toy):
    X, y, _ = toy
    splits = make_splits("random", len(X))
    oof_r, _ = cross_validate("ridge", X, y, splits)
    oof_d, _ = cross_validate("dummy", X, y, splits)
    assert mae(y, oof_r) < 0.2 * mae(y, oof_d)


def test_bootstrap_ci_brackets_point_estimate(toy):
    X, y, _ = toy
    p = y + np.random.default_rng(1).normal(scale=0.5, size=len(y))
    lo, hi = bootstrap_ci(y, p, n_boot=300)
    assert lo < mae(y, p) < hi


def test_learning_curve_improves(toy):
    X, y, _ = toy
    rows = learning_curve("ridge", X, y, sizes=[15, 200], repeats=2)
    small = np.mean([r["mae"] for r in rows if r["n_train"] == 15])
    large = np.mean([r["mae"] for r in rows if r["n_train"] == 200])
    assert large < small


def test_paired_bootstrap_detects_better_model():
    from crystalrep.probes import paired_bootstrap_diff

    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    good = y + rng.normal(scale=0.5, size=2000)
    bad = y + rng.normal(scale=0.6, size=2000)
    r = paired_bootstrap_diff(y, good, bad, n_boot=500)
    assert r["delta"] > 0 and r["lo"] > 0 and r["frac_a_better"] > 0.95
    same = paired_bootstrap_diff(y, good, good, n_boot=100)
    assert same["delta"] == 0 and same["lo"] == 0 == same["hi"]


def test_clip_prevents_extrapolation_blowup():
    """A feature that is ~constant in train but not in test must not explode the probe."""
    from crystalrep.probes import make_probe

    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(200, 5))
    X_tr[:, 0] = 1.0 + 1e-6 * rng.normal(size=200)  # near-constant in the training fold
    y_tr = X_tr[:, 1] + 0.1 * rng.normal(size=200)
    X_te = rng.normal(size=(50, 5))
    X_te[:, 0] = 5.0  # out of distribution: 4e6 standard deviations away
    pred = make_probe("ridge").fit(X_tr, y_tr).predict(X_te)
    assert np.abs(pred).max() < 50


def test_log_target_reports_original_units():
    from crystalrep.probes import cross_validate

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.exp(X[:, 0] + 0.05 * rng.normal(size=300))  # log-normal, positive
    splits = make_splits("random", len(y))
    oof_log, _ = cross_validate("ridge", X, y, splits, target_transform="log")
    oof_raw, _ = cross_validate("ridge", X, y, splits)
    assert np.all(oof_log > 0)  # back-transformed predictions live in y units
    assert mae(y, oof_log) < mae(y, oof_raw)


def test_version_guard(tmp_path, monkeypatch):
    import crystalrep.results as res

    monkeypatch.setattr(res, "RESULTS", tmp_path)
    (tmp_path / "probes.csv").write_text("task\n")  # pre-versioning results => v1
    with pytest.raises(SystemExit):
        res.check_version(2)
    res.check_version(1)  # matching version is fine and records it
    assert (tmp_path / "PROBE_VERSION").read_text().strip() == "1"


def test_log_target_predictions_stay_in_training_range():
    from crystalrep.probes import LogTargetRegressor, make_probe

    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = np.exp(rng.normal(size=100))
    m = make_probe("ridge", target_transform="log").fit(X, y)
    assert isinstance(m, LogTargetRegressor)
    p = m.predict(1e6 * rng.normal(size=(20, 3)))  # absurd inputs
    assert p.min() >= y.min() - 1e-9 and p.max() <= y.max() + 1e-9
