"""Compute frozen embeddings for one encoder over one or more tasks (resumable).

Run it from the encoder's own environment (see configs/encoders.yaml -> env):

    envs/.venv-mace/bin/python   scripts/embed.py --encoder mace_mp_small --tasks jdft2d phonons
    envs/.venv-chgnet/bin/python scripts/embed.py --encoder chgnet --tasks all
    envs/.venv-analysis/bin/python scripts/embed.py --encoder soap_geom --tasks all

Output: cache/embeddings/<encoder>-<hash>/<task>/embeddings.npz  (ids, mean, std[, native])
"""

from __future__ import annotations

import argparse
import time

from tqdm import tqdm

from crystalrep.config import EMBEDDINGS, data_config
from crystalrep.data.matbench import processed_path
from crystalrep.encoders import build_encoder
from crystalrep.io import iter_records
from crystalrep.store import ArrayStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument(
        "--device", default="cpu", help="cpu | mps (MACE/Orb on mps: try smoke test first)"
    )
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tasks = list(data_config()["tasks"]) if args.tasks == ["all"] else args.tasks
    enc = build_encoder(args.encoder, device=args.device)
    key = enc.cache_key()
    print(f"encoder={args.encoder}  cache_key={key}")

    for task in tasks:
        store = ArrayStore(
            EMBEDDINGS / key / task, args.chunk_size, meta={**enc.meta(), "task": task}
        )
        done = store.done_ids()
        todo = (
            r
            for i, r in enumerate(iter_records(processed_path(task)))
            if r["id"] not in done and (args.limit is None or i < args.limit)
        )
        t0, n_ok, n_fail = time.time(), 0, 0
        for rec in tqdm(todo, desc=task):
            try:
                store.add(rec["id"], enc.embed(rec["structure"]))
                n_ok += 1
            except Exception as exc:  # keep going overnight; inspect failed.json afterwards
                store.add_failure(rec["id"], f"{type(exc).__name__}: {exc}")
                n_fail += 1
        out = store.finalize()
        dt = time.time() - t0
        print(f"[{task}] +{n_ok} ok, {n_fail} failed, {dt:.0f} s  -> {out}")


if __name__ == "__main__":
    main()
