"""Module 1: CLIP-style alignment between frozen structure and frozen text embeddings.

Only two small projection heads (and a temperature) are trained, with the symmetric InfoNCE
loss of CLIP. Retrieval is evaluated on a *fixed-size* candidate pool, averaged over several
random pools, so numbers are comparable across splits whose test sets differ in size.
Chance level for Recall@k on a pool of P is k/P.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

CLIP = 10.0


class Standardizer:
    """Per-feature standardisation fit on the training split, then clipped to +-CLIP."""

    def fit(self, X: np.ndarray) -> Standardizer:
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mu) / self.sd, -CLIP, CLIP).astype(np.float32)

    def state(self) -> dict:
        return {"mu": self.mu, "sd": self.sd}


@dataclass
class AlignConfig:
    hidden: int = 512
    out_dim: int = 256
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 15
    init_temperature: float = 0.07
    extra: dict = field(default_factory=dict)


def _heads(d_struct: int, d_text: int, cfg: AlignConfig):
    import torch
    from torch import nn

    def head(d_in):
        return nn.Sequential(
            nn.Linear(d_in, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.out_dim),
        )

    model = nn.ModuleDict({"struct": head(d_struct), "text": head(d_text)})
    model.logit_scale = nn.Parameter(torch.tensor(math.log(1 / cfg.init_temperature)))
    return model


def _clip_loss(model, xs, xt):
    import torch
    import torch.nn.functional as F

    zs = F.normalize(model["struct"](xs), dim=-1)
    zt = F.normalize(model["text"](xt), dim=-1)
    scale = model.logit_scale.clamp(max=math.log(100)).exp()
    logits = scale * zs @ zt.T
    target = torch.arange(len(xs), device=xs.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def _eval_loss(model, Xs, Xt, batch_size: int, seed: int) -> float:
    """Mean InfoNCE over fixed (seeded) batches of the validation set."""
    import torch

    model.eval()
    perm = np.random.default_rng(seed).permutation(len(Xs))
    losses = []
    with torch.no_grad():
        for s in range(0, len(perm) - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            losses.append(
                float(_clip_loss(model, torch.from_numpy(Xs[idx]), torch.from_numpy(Xt[idx])))
            )
    return float(np.mean(losses)) if losses else float("nan")


def train_alignment(
    Xs_tr: np.ndarray,
    Xt_tr: np.ndarray,
    Xs_va: np.ndarray,
    Xt_va: np.ndarray,
    cfg: AlignConfig | None = None,
    seed: int = 0,
):
    """Train projection heads with early stopping on validation InfoNCE. Inputs: standardised."""
    import torch

    cfg = cfg or AlignConfig()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _heads(Xs_tr.shape[1], Xt_tr.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    bs = min(cfg.batch_size, len(Xs_va))

    best, best_state, bad, history = float("inf"), None, 0, []
    for _epoch in range(cfg.max_epochs):
        model.train()
        perm = rng.permutation(len(Xs_tr))
        for s in range(
            0, len(perm) - cfg.batch_size + 1, cfg.batch_size
        ):  # drop last: fixed #negatives
            idx = perm[s : s + cfg.batch_size]
            loss = _clip_loss(model, torch.from_numpy(Xs_tr[idx]), torch.from_numpy(Xt_tr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = _eval_loss(model, Xs_va, Xt_va, bs, seed)
        history.append(val)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "epochs": len(history),
        "best_epoch": int(np.argmin(history)) + 1,
        "val_loss": best,
    }


def project(model, Xs: np.ndarray | None = None, Xt: np.ndarray | None = None):
    """L2-normalised projections (numpy). Either side may be omitted."""
    import torch
    import torch.nn.functional as F

    out = []
    with torch.no_grad():
        for key, X in (("struct", Xs), ("text", Xt)):
            out.append(
                None if X is None else F.normalize(model[key](torch.from_numpy(X)), dim=-1).numpy()
            )
    return tuple(out)


def _ranks(sim: np.ndarray) -> np.ndarray:
    """Rank (1 = best) of the matching item (diagonal) in each row. Ties count half."""
    diag = np.diag(sim)[:, None]
    greater = (sim > diag).sum(1)
    ties = (sim == diag).sum(1) - 1
    return 1 + greater + 0.5 * ties


def retrieval_metrics(
    Zs: np.ndarray, Zt: np.ndarray, pool_size: int = 1000, n_pools: int = 5, seed: int = 0
) -> dict[str, float]:
    """Text->structure and structure->text retrieval, averaged over random fixed-size pools."""
    rng = np.random.default_rng(seed)
    pool_size = min(pool_size, len(Zs))
    acc: dict[str, list[float]] = {}
    for _ in range(n_pools):
        idx = rng.choice(len(Zs), size=pool_size, replace=False)
        sim = Zt[idx] @ Zs[idx].T  # rows: text queries, cols: structures
        for name, r in (("t2s", _ranks(sim)), ("s2t", _ranks(sim.T))):
            for k in (1, 5, 10):
                acc.setdefault(f"{name}_R@{k}", []).append(float((r <= k).mean()))
            acc.setdefault(f"{name}_MRR", []).append(float((1 / r).mean()))
            acc.setdefault(f"{name}_medrank", []).append(float(np.median(r)))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["pool_size"] = pool_size
    out["chance_R@1"] = 1 / pool_size
    return out


def split_indices(
    n: int, kind: str, seed: int, groups: np.ndarray | None = None, test_frac=0.1, val_frac=0.1
):
    """train/val/test index arrays. kind="random", or "cluster" (whole groups held out as test)."""
    rng = np.random.default_rng(seed)
    if kind == "random":
        perm = rng.permutation(n)
        n_te, n_va = int(test_frac * n), int(val_frac * n)
        return perm[n_te + n_va :], perm[n_te : n_te + n_va], perm[:n_te]
    if kind == "cluster":
        uniq = rng.permutation(np.unique(groups))
        te_groups, total, target = [], 0, test_frac * n
        for g in uniq:  # add whole clusters until ~test_frac of the samples is held out
            if total >= target:
                break
            te_groups.append(g)
            total += int((groups == g).sum())
        te_mask = np.isin(groups, te_groups)
        te = np.flatnonzero(te_mask)
        rest = rng.permutation(np.flatnonzero(~te_mask))
        n_va = int(val_frac * n)
        return rest[n_va:], rest[:n_va], te
    raise ValueError(kind)
