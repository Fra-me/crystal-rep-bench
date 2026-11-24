"""Natural-language search over crystal structures with a trained alignment model.  [analysis env]

    python scripts/query_demo.py "layered structure with edge-sharing octahedra"
    python scripts/query_demo.py --struct orb_v3_direct_omat --variant masked --k 5 \\
        "tetrahedral lithium sites in a cubic framework"

Searches only the *held-out test structures* of that model's split, so every hit is a
structure the heads never saw in training. Queries get the same masking as the model's text
variant (with "masked", formulas you type are replaced by [FORMULA] before encoding).
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np

from crystalrep.align import AlignConfig, Standardizer, _heads, project
from crystalrep.config import RESULTS, TEXTS, load_yaml
from crystalrep.data.matbench import processed_path
from crystalrep.data.text import clean_text, mask_chemistry, mask_prototype
from crystalrep.features import load_features, load_task
from crystalrep.io import iter_records
from crystalrep.text_encoders import TextEncoder


def _prepare_query(q: str, variant: str) -> str:
    q = clean_text(q)
    if variant in ("masked", "masked_proto"):
        q = mask_chemistry(q)
    if variant == "masked_proto":
        q = mask_prototype(q)
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--struct", default="orb_v3_direct_omat")
    ap.add_argument("--variant", default="masked")
    ap.add_argument("--split", default="random")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    import torch
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    ck = torch.load(
        RESULTS / "align_models" / f"{args.struct}__{args.variant}__{args.split}.pt",
        weights_only=False,
    )
    model = _heads(*ck["dims"], AlignConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ss, ts = Standardizer(), Standardizer()
    ss.mu, ss.sd = ck["struct_scaler"]["mu"], ck["struct_scaler"]["sd"]
    ts.mu, ts.sd = ck["text_scaler"]["mu"], ck["text_scaler"]["sd"]

    task = load_yaml("align.yaml")["task"]
    data = load_task(task)
    row_of = {i: k for k, i in enumerate(data.ids.tolist())}
    test_ids = ck["test_ids"]
    rows = np.array([row_of[i] for i in test_ids])
    Xs = load_features(ck["struct"]["name"], task, ck["struct"]["pooling"])[rows]
    Zs, _ = project(model, ss.transform(Xs))

    enc = TextEncoder(ck["text_encoder"]["encoder"], ck["text_encoder"]["max_length"])
    prepared = [_prepare_query(q, args.variant) for q in args.queries]
    _, Zq = project(model, Xt=ts.transform(enc.embed(prepared)))

    wanted = set(test_ids)
    structs = {r["id"]: r for r in iter_records(processed_path(task)) if r["id"] in wanted}
    first_sentence = {}
    with gzip.open(TEXTS / task / "texts.jsonl.gz", "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["id"] in wanted:
                first_sentence[rec["id"]] = clean_text(rec["text"]).split(". ")[0]

    print(f"model: {args.struct} | text: {args.variant} | split: {args.split} | "
          f"searching {len(test_ids)} held-out structures\n")  # fmt: skip
    for q, qp, zq in zip(args.queries, prepared, Zq, strict=True):
        print(f'QUERY: "{q}"' + (f'\n  (as encoded: "{qp}")' if qp != q else ""))
        sims = Zs @ zq
        for rank, j in enumerate(np.argsort(-sims)[: args.k], 1):
            sid = test_ids[j]
            s = structs[sid]["structure"]
            try:
                sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
            except Exception:
                sg = "?"
            print(f"  {rank}. {s.composition.reduced_formula:12s} {sg:10s} "
                  f"gap={structs[sid]['target']:.2f} eV  sim={sims[j]:.3f}")  # fmt: skip
            print(f"     {first_sentence.get(sid, '')[:110]}")
        print()


if __name__ == "__main__":
    main()
