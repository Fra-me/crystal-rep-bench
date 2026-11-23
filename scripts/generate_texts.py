"""Generate Robocrystallographer descriptions in parallel (resumable).  [analysis env]

    python scripts/generate_texts.py --tasks mp_gap --workers 8

Slow (~1-2 s/structure/core): run overnight. Rerunning the same command resumes.
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

from tqdm import tqdm

from crystalrep.config import TEXTS
from crystalrep.data.matbench import processed_path
from crystalrep.data.text import describe_record
from crystalrep.io import iter_records
from crystalrep.store import TextStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["mp_gap"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="only the first N structures (testing)")
    args = ap.parse_args()

    for task in args.tasks:
        store = TextStore(
            TEXTS / task, chunk_size=100, meta={"generator": "robocrys", "task": task}
        )
        done = store.done_ids()
        todo = [
            r
            for i, r in enumerate(iter_records(processed_path(task)))
            if r["id"] not in done and (args.limit is None or i < args.limit)
        ]
        print(f"[{task}] {len(done)} already done, {len(todo)} to go, {args.workers} workers")
        t0, n_fail = time.time(), 0
        with Pool(args.workers) as pool:
            for item_id, value, err in tqdm(
                pool.imap_unordered(describe_record, todo, chunksize=4), total=len(todo)
            ):
                if err is None:
                    store.add(item_id, value)
                else:
                    store.add_failure(item_id, err)
                    n_fail += 1
        out = store.finalize()
        print(f"[{task}] wrote {out}  failures={n_fail}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
