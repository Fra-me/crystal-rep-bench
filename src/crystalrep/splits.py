"""Train/test splits of increasing difficulty. All return a list of (train_idx, test_idx).

random   : shuffled K-fold. What most papers report; neighbours of every test point are in train.
chemsys  : grouped by chemical system ("Li-P-S"): no test compound shares its element set
           with any training compound. Probes chemical extrapolation.
cluster  : leave-cluster-out CV (Meredig et al. 2018). Structures are clustered in a
           structure+composition descriptor space (SOAP-geometry + Magpie, PCA, k-means) and
           whole clusters are held out. Probes extrapolation to unseen *kinds* of materials.
The gap between `random` and the grouped splits is a direct measure of how optimistic a
random-split benchmark is.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

Split = tuple[np.ndarray, np.ndarray]


def random_splits(n: int, n_splits: int = 5, seed: int = 0) -> list[Split]:
    return list(KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def group_splits(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[Split]:
    gkf = GroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(gkf.split(np.arange(len(groups)), groups=groups))


def cluster_labels(
    X: np.ndarray, n_clusters: int = 50, n_components: int = 30, seed: int = 0
) -> np.ndarray:
    Z = StandardScaler().fit_transform(X)
    Z = PCA(min(n_components, Z.shape[1], Z.shape[0] - 1), random_state=seed).fit_transform(Z)
    k = min(n_clusters, len(Z) // 5)
    return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)


def make_splits(
    kind: str,
    n: int,
    *,
    chemsys: np.ndarray | None = None,
    cluster_features: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> list[Split]:
    if kind == "random":
        return random_splits(n, n_splits, seed)
    if kind == "chemsys":
        return group_splits(chemsys, n_splits, seed)
    if kind == "cluster":
        return group_splits(cluster_labels(cluster_features, seed=seed), n_splits, seed)
    raise ValueError(f"unknown split kind {kind!r}")
