"""Embed Robocrystallographer descriptions with a frozen text encoder (resumable).  [analysis env]

    python scripts/embed_texts.py                                   # MatSciBERT, all 3 variants
    python scripts/embed_texts.py --variants full --limit 200       # quick test
    python scripts/embed_texts.py --subset 10000 --dtype float16    # faster: 10k structures, fp16
    python scripts/embed_texts.py --benchmark                       # time devices/dtypes, write nothing

Output: cache/text_embeddings/<model>-<hash>/<task>/<variant>/embeddings.npz  (ids, mean)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from tqdm import tqdm

from crystalrep.config import CACHE
from crystalrep.data.text import VARIANTS, load_texts
from crystalrep.store import ArrayStore
from crystalrep.text_encoders import DEFAULT_MODEL, TextEncoder

TEXT_EMB = CACHE / "text_embeddings"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mp_gap")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="mps | cpu (default: mps if available)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--subset", type=int, default=None, help="random subset of N structures")
    ap.add_argument("--limit", type=int, default=None, help="first N only (testing)")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    if args.benchmark:
        return benchmark(args)

    enc = TextEncoder(args.model, args.max_length, args.device, args.dtype)
    key = enc.cache_key()
    print(f"text encoder={args.model}  cache_key={key}")

    for variant in args.variants:
        ids, texts = load_texts(args.task, variant)
        if args.subset and args.subset < len(ids):
            # Same seeded subset for every variant, so the three variants stay paired.
            keep = np.sort(np.random.default_rng(0).choice(len(ids), args.subset, replace=False))
            ids, texts = [ids[i] for i in keep], [texts[i] for i in keep]
        if args.limit:
            ids, texts = ids[: args.limit], texts[: args.limit]
        root = TEXT_EMB / key / args.task / variant
        store = ArrayStore(
            root, chunk_size=512, meta={**enc.meta(), "task": args.task, "variant": variant}
        )
        done = store.done_ids()
        todo = [i for i in range(len(ids)) if ids[i] not in done]
        # Batch texts of similar length together: much less padding, ~2x faster on long tails.
        todo.sort(key=lambda i: len(texts[i]))
        t0 = time.time()
        enc.n_truncated = enc.n_seen = 0
        for s in tqdm(range(0, len(todo), args.batch_size), desc=variant):
            batch = todo[s : s + args.batch_size]
            vecs = enc.embed([texts[i] for i in batch])
            for i, v in zip(batch, vecs, strict=True):
                store.add(ids[i], {"mean": v})
        out = store.finalize()
        stats = {
            "n_new": len(todo),
            "n_truncated": enc.n_truncated,
            "seconds": round(time.time() - t0),
        }
        (root / "stats.json").write_text(json.dumps(stats, indent=2))
        frac = enc.n_truncated / max(enc.n_seen, 1)
        rate = len(todo) / max(time.time() - t0, 1e-9)
        print(
            f"[{variant}] {len(todo)} new on {enc.device}/{args.dtype} ({rate:.1f} texts/s), "
            f"{frac:.1%} truncated at {args.max_length} tokens -> {out}"
        )


def benchmark(args) -> None:
    """Time 3 batches of the *longest* texts on each device/dtype. Writes nothing."""
    import torch

    _, texts = load_texts(args.task, "full")
    texts = sorted(texts, key=len)[-3 * args.batch_size :]  # worst case: long texts
    combos = [("cpu", "float32")]
    if torch.backends.mps.is_available():
        combos += [("mps", "float32"), ("mps", "float16")]
    for device, dtype in combos:
        enc = TextEncoder(args.model, args.max_length, device, dtype)
        enc.embed(texts[: args.batch_size])  # warm-up (loading, kernel compilation)
        t0 = time.time()
        for s in range(0, len(texts), args.batch_size):
            enc.embed(texts[s : s + args.batch_size])
        rate = len(texts) / (time.time() - t0)
        print(
            f"{device:4s} {dtype:8s}: {rate:6.1f} texts/s on the longest texts "
            f"-> at most ~{30000 / rate / 60:.0f} min for 3 variants x 10k"
        )


if __name__ == "__main__":
    main()
