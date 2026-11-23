"""Check that an encoder loads and embeds a structure in *this* environment, and time it.

    envs/.venv-mace/bin/python scripts/smoke_test.py --encoder mace_mp_small --device cpu
    envs/.venv-mace/bin/python scripts/smoke_test.py --encoder mace_mp_small --device mps

Test cell: perturbed 2x2x2 rock-salt NaCl (64 atoms), close in size to typical Matbench entries.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from pymatgen.core import Lattice, Structure

from crystalrep.encoders import build_encoder


def test_structure() -> Structure:
    s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    s.make_supercell([2, 2, 2])
    s.perturb(0.05, min_distance=0.0)  # break symmetry so features are not trivially identical
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    s = test_structure()
    enc = build_encoder(args.encoder, device=args.device)
    t0 = time.time()
    enc.ensure_loaded()
    print(
        f"loaded {args.encoder} on {args.device} in {time.time() - t0:.1f} s; key={enc.cache_key()}"
    )

    out = enc.embed(s)  # warm-up
    times = []
    for _ in range(args.repeats):
        t0 = time.time()
        out = enc.embed(s)
        times.append(time.time() - t0)
    for k, v in out.items():
        v = np.asarray(v)
        assert np.all(np.isfinite(v)), f"non-finite values in {k}"
        print(f"  {k:7s} dim={v.shape[0]:5d}  |x|={np.linalg.norm(v):.3f}")
    print(f"  {len(s)} atoms: {np.median(times) * 1e3:.0f} ms/structure (median of {args.repeats})")
    print("OK")


if __name__ == "__main__":
    main()
