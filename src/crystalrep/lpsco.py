"""Module 3b: oxygen-doped Li6PS5Cl (LPSCO) argyrodite — DFT reference data and hull analysis.

Composition: Li6 P S_{5(1-x)} O_{5x} Cl, i.e. x is the fraction of S replaced by O
(x = 1 is the all-oxide end member Li6PO5Cl).

Data layout (author's thesis, PBE, ISIF=3 relaxations of a 2x1x1 supercell, 104 atoms, 8 f.u.):

    GeomOpt/OX_in_{12.5,37.5,62.5}dis/<x>/<sites>/<cfg>.vasp     (12.5%, 37.5% disorder)
    GeomOpt/OX_in_62.5dis/<x>/<sites>/<cfg>/POSCAR               (62.5% disorder)

* disorder: % of S/Cl anti-site disorder between the 4a and 4d sites
* x       : n_O / 40 (the number of S in the undoped supercell)
* sites   : how the n_O oxygens are distributed: "16e", "4d", "50-16e_25-4d_25-4a", ...
* cfg     : geometrically distinct configuration number; CSV names may carry rerun suffixes
            ("6_again", "2_AGAIN", "4_again1", "3_again_EDIFFG") that refer to the same POSCAR
Energies come from one CSV per disorder level with rows "<x>/<sites>/<cfg>,E0". The rows "0"
and "1" are the end members. The POSCARs are the *initial* (pre-relaxation) structures.

Every CSV row is resolved to a POSCAR on disk and checked against it (atom count and number of
oxygens). Rows that cannot be resolved are reported, never silently dropped.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N_FU = 8  # formula units in the 2x1x1 supercell
N_S0 = 40  # S atoms in the undoped supercell
N_ATOMS = 104
SITES = ("16e", "4d", "4a")
DISORDERS = ("12.5", "37.5", "62.5")

_SUFFIX_RE = re.compile(r"^(?P<base>\d+|[A-Za-z]+?)(?:[_-]?again.*)?$", re.IGNORECASE)
_SITE_TYPO_RE = re.compile(r"_(\d+)_(16e|4a|4d)\b")  # "81-16e_19_4a" -> "81-16e_19-4a"


@dataclass
class Row:
    disorder: str
    csv_path: str
    x: float
    sites: str | None  # None for end members; typos normalised ("81-16e_19_4a" -> "...19-4a")
    cfg: str | None  # as written in the CSV (may include rerun suffix)
    energy: float
    cfg_base: str | None = None
    sites_raw: str | None = None  # as written in the CSV (folders on disk may share the typo)
    poscar: Path | None = None
    issue: str | None = None
    site_counts: dict = field(default_factory=dict)


def config_base(cfg: str) -> str:
    """'6_again' -> '6', '2_AGAIN' -> '2', '4_again1' -> '4', 'spread' -> 'spread'."""
    m = _SUFFIX_RE.match(cfg)
    if not m:
        raise ValueError(f"cannot parse configuration name {cfg!r}")
    return m.group("base")


def normalise_sites(label: str) -> str:
    return _SITE_TYPO_RE.sub(r"_\1-\2", label)


def parse_site_counts(label: str, n_o: int) -> dict[str, int]:
    """'50-16e_25-4d_25-4a' with 4 O -> {'16e': 2, '4d': 1, '4a': 1}; '16e' -> all in 16e."""
    if label in SITES:
        return {s: (n_o if s == label else 0) for s in SITES}
    counts = dict.fromkeys(SITES, 0)
    pct = {}
    for part in label.split("_"):
        p, site = part.split("-")
        pct[site] = float(p)
    # Percentages are rounded in folder names (66/33, 29/71, 16/83): round counts, then fix the
    # largest share so the total equals n_o.
    for site, p in pct.items():
        counts[site] = int(round(p / 100 * n_o))
    diff = n_o - sum(counts.values())
    if diff:
        counts[max(pct, key=pct.get)] += diff
    return counts


def read_energy_csv(path: Path, disorder: str) -> list[Row]:
    rows = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for rec in reader:
            if not rec or not rec[0].strip():
                continue
            key, energy = rec[0].strip(), float(rec[1])
            parts = key.split("/")
            x = float(parts[0])
            raw = parts[1] if len(parts) > 1 else None
            sites = normalise_sites(raw) if raw else None
            cfg = parts[2] if len(parts) > 2 else None
            rows.append(Row(disorder, key, x, sites, cfg, energy, sites_raw=raw))
    return rows


def _structure_files(folder: Path) -> list[Path]:
    """All POSCAR-like files below `folder` (*.vasp or files named POSCAR)."""
    if not folder.is_dir():
        return []
    return sorted([*folder.rglob("*.vasp"), *folder.rglob("POSCAR")])


def resolve_poscar(geomopt: Path, row: Row) -> tuple[Path | None, str | None]:
    """Map a CSV row to its initial POSCAR. Returns (path, None) or (None, reason)."""
    if row.sites is None:  # end members: x=1 lives in GeomOpt; x=0 is supplied separately
        if row.x == 0:
            return None, "x=0 end member: path supplied separately"
        folder = geomopt / f"OX_in_{row.disorder}dis" / _x_dir(row.x)
        files = _structure_files(folder)
        return (files[0], None) if len(files) == 1 else (None, f"{len(files)} POSCARs in {folder}")
    x_dir = geomopt / f"OX_in_{row.disorder}dis" / _x_dir(row.x)
    # Folder names may carry the same typo as the CSV: try the name as written first.
    folder = next((x_dir / n for n in (row.sites_raw, row.sites) if (x_dir / n).is_dir()), None)
    if folder is None:
        return None, f"missing folder {x_dir / row.sites}"
    if row.cfg is None:  # single configuration of this kind, no numbering
        files = _structure_files(folder)
        return (files[0], None) if len(files) == 1 else (None, f"{len(files)} POSCARs, expected 1")
    base = config_base(row.cfg)
    candidates = [folder / f"{base}.vasp", folder / f"{row.cfg}.vasp"]
    for sub in (base, row.cfg):  # "<cfg>/POSCAR" or "<cfg>/POSCAR.vasp" (62.5% layout)
        candidates += [folder / sub / "POSCAR", folder / sub / "POSCAR.vasp"]
    for cand in candidates:
        if cand.is_file():
            return cand, None
    return None, f"no POSCAR for configuration {base!r} in {folder}"


def _x_dir(x: float) -> str:
    """0.1 -> '0.1', 1.0 -> '1', 0.025 -> '0.025' (folder names as written by the author)."""
    return "1" if x == 1 else f"{x:g}"


def build(
    geomopt: Path, csvs: dict[str, Path], x0_poscars: dict[str, Path]
) -> tuple[list[Row], list[Row]]:
    """Resolve, validate and de-duplicate all rows. Returns (good_rows, rejected_rows)."""
    from pymatgen.core import Structure

    good, bad = [], []
    for disorder, path in csvs.items():
        rows = read_energy_csv(path, disorder)
        # Duplicates of the same initial configuration (e.g. "2" and "2_AGAIN"): keep the rerun.
        by_key: dict[tuple, Row] = {}
        for r in rows:
            r.cfg_base = config_base(r.cfg) if r.cfg else None
            key = (r.x, r.sites, r.cfg_base)
            prev = by_key.get(key)
            if prev is None or (r.cfg and r.cfg != r.cfg_base):  # a suffixed rerun wins
                if prev is not None:
                    prev.issue = f"superseded by rerun {r.csv_path}"
                    bad.append(prev)
                by_key[key] = r
            else:
                r.issue = f"superseded by rerun {prev.csv_path}"
                bad.append(r)
        for r in by_key.values():
            if r.x == 0:
                r.poscar = x0_poscars.get(disorder)
                r.issue = None if r.poscar and Path(r.poscar).is_file() else "x=0 POSCAR not found"
            else:
                r.poscar, r.issue = resolve_poscar(geomopt, r)
            if r.issue is None:
                s = Structure.from_file(r.poscar)
                n_o = int(round(r.x * N_S0))
                comp = s.composition
                if len(s) != N_ATOMS:
                    r.issue = f"{len(s)} atoms, expected {N_ATOMS}"
                elif int(comp["O"]) != n_o or int(comp["S"]) + int(comp["O"]) != N_S0:
                    r.issue = f"POSCAR has O={int(comp['O'])}, S={int(comp['S'])}; expected O={n_o}"
                elif r.sites:
                    r.site_counts = parse_site_counts(r.sites, n_o)
            (good if r.issue is None else bad).append(r)
    return good, bad


# -- thermodynamics ------------------------------------------------------------------------
def formation_energies(x: np.ndarray, e: np.ndarray, e0: float, e1: float) -> np.ndarray:
    """meV per formula unit relative to the x=0 and x=1 end members (same method for all)."""
    return 1000 * (e - (1 - x) * e0 - x * e1) / N_FU


def lower_hull(x: np.ndarray, ef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices of the lower convex hull of (x, ef), using the minimum ef at each x."""
    xs = np.unique(x)
    pts = sorted((xi, ef[x == xi].min()) for xi in xs)
    hull: list[tuple[float, float]] = []
    for p in pts:  # Andrew's monotone chain, lower half
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = map(np.array, zip(*hull, strict=True))
    return hx, hy


def e_above_hull(x: np.ndarray, ef: np.ndarray) -> np.ndarray:
    hx, hy = lower_hull(x, ef)
    return ef - np.interp(x, hx, hy)
