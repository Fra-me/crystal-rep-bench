"""Housekeeping for results/: legacy names and duplicate rows."""

from __future__ import annotations

import pandas as pd

from .config import RESULTS

KEY = ["task", "rep", "pooling", "probe", "split"]
# Old split name -> new name. The old "cluster" split was defined in the SOAP+Magpie space
# with the same seed, so its numbers are identical to "cluster_classical".
LEGACY_SPLITS = {"cluster": "cluster_classical"}


def migrate_results(verbose: bool = True) -> None:
    """Rename legacy split names in probes.csv and oof/ files; drop duplicate rows. Idempotent."""
    csv = RESULTS / "probes.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        n_renamed = int(df["split"].isin(list(LEGACY_SPLITS)).sum())
        df["split"] = df["split"].replace(LEGACY_SPLITS)
        n_before = len(df)
        df = df.drop_duplicates(subset=KEY, keep="first")
        if n_renamed or len(df) != n_before:
            df.to_csv(csv, index=False)
            if verbose:
                print(
                    f"[migrate] renamed {n_renamed} rows, dropped {n_before - len(df)} duplicates"
                )
    for old, new in LEGACY_SPLITS.items():
        for p in (RESULTS / "oof").glob(f"*__{old}.npz"):
            target = p.with_name(p.name.replace(f"__{old}.npz", f"__{new}.npz"))
            if target.exists():
                p.unlink()  # same numbers already stored under the new name
            else:
                p.rename(target)


def check_version(probe_version: int) -> None:
    """Refuse to append to results computed with a different probe definition."""
    vfile = RESULTS / "PROBE_VERSION"
    has_results = (RESULTS / "probes.csv").exists()
    if vfile.exists():
        found = int(vfile.read_text().strip())
    else:
        found = 1 if has_results else probe_version  # results predating versioning are v1
    if found != probe_version:
        raise SystemExit(
            f"results/ was computed with probe version {found}, code is at {probe_version}.\n"
            f"Archive it and recompute:  mv results results_v{found} && mkdir results"
        )
    RESULTS.mkdir(exist_ok=True)
    vfile.write_text(f"{probe_version}\n")


def read_probes() -> pd.DataFrame:
    migrate_results(verbose=False)
    return pd.read_csv(RESULTS / "probes.csv").drop_duplicates(subset=KEY, keep="first")
