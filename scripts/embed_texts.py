"""Embed Robocrystallographer descriptions with a frozen text encoder (resumable).  [analysis env]

    python scripts/embed_texts.py                                   # MatSciBERT, all 3 variants
    python scripts/embed_texts.py --variants full --limit 200       # quick test
    python scripts/embed_texts.py --model sentence-transformers/all-MiniLM-L6-v2 --max-length 256

Output: cache/text_embeddings/<model>-<hash>/<task>/<variant>/embeddings.npz  (ids, mean)
"""

from __future__ import annotations

import argparse
import json
import time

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
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    enc = TextEncoder(args.model, args.max_length, args.device)
    key = enc.cache_key()
    print(f"text encoder={args.model}  cache_key={key}")

    for variant in args.variants:
        ids, texts = load_texts(args.task, variant)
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
        print(
            f"[{variant}] {len(todo)} new, {frac:.1%} truncated at {args.max_length} tokens -> {out}"
        )


if __name__ == "__main__":
    main()
