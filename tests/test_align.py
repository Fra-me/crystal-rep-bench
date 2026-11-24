import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crystalrep.align import (  # noqa: E402
    AlignConfig,
    Standardizer,
    _ranks,
    project,
    retrieval_metrics,
    split_indices,
    train_alignment,
)


def _paired(n=1200, ds=24, dt=40, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 8))
    Xs = latent @ rng.normal(size=(8, ds)) + noise * rng.normal(size=(n, ds))
    Xt = latent @ rng.normal(size=(8, dt)) + noise * rng.normal(size=(n, dt))
    return Xs.astype(np.float32), Xt.astype(np.float32)


def _fit_eval(Xs, Xt, seed=0):
    tr, va, te = split_indices(len(Xs), "random", seed)
    ss, ts = Standardizer().fit(Xs[tr]), Standardizer().fit(Xt[tr])
    cfg = AlignConfig(hidden=64, out_dim=32, batch_size=128, max_epochs=60, patience=8)
    model, info = train_alignment(
        ss.transform(Xs[tr]),
        ts.transform(Xt[tr]),
        ss.transform(Xs[va]),
        ts.transform(Xt[va]),
        cfg,
        seed,
    )
    Zs, Zt = project(model, ss.transform(Xs[te]), ts.transform(Xt[te]))
    return retrieval_metrics(Zs, Zt, pool_size=100, n_pools=3), info


def test_alignment_learns_true_pairs():
    m, info = _fit_eval(*_paired())
    assert m["t2s_R@1"] > 10 * m["chance_R@1"]
    assert m["t2s_R@10"] > 0.5
    assert 1 <= info["best_epoch"] <= info["epochs"]


def test_shuffled_pairs_stay_near_chance():
    Xs, Xt = _paired()
    Xt = Xt[np.random.default_rng(1).permutation(len(Xt))]  # destroy the pairing
    m, _ = _fit_eval(Xs, Xt)
    assert m["t2s_R@1"] < 4 * m["chance_R@1"]


def test_ranks_and_ties():
    sim = np.array([[0.9, 0.1, 0.2], [0.5, 0.5, 0.1], [0.3, 0.8, 0.4]])
    np.testing.assert_allclose(_ranks(sim), [1.0, 1.5, 2.0])


def test_split_indices_partition_and_cluster_disjoint():
    groups = np.repeat(np.arange(20), 50)
    for kind in ["random", "cluster"]:
        tr, va, te = split_indices(1000, kind, 0, groups)
        assert len(set(tr) | set(va) | set(te)) == 1000
        assert not (set(tr) & set(te)) and not (set(va) & set(te))
    tr, va, te = split_indices(1000, "cluster", 0, groups)
    assert not set(groups[te]) & set(groups[np.concatenate([tr, va])])
