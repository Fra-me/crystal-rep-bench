import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from crystalrep.lpsco import (
    build,
    config_base,
    e_above_hull,
    formation_energies,
    lower_hull,
    normalise_sites,
    parse_site_counts,
)


@pytest.mark.parametrize(
    "cfg,base",
    [("6", "6"), ("6_again", "6"), ("2_AGAIN", "2"), ("4_again1", "4"), ("1_againagain", "1"),
     ("3_again_EDIFFG", "3"), ("4_AGAIN_AGAIN", "4"), ("2_again_again", "2"), ("spread", "spread")],
)  # fmt: skip
def test_config_base(cfg, base):
    assert config_base(cfg) == base


def test_normalise_sites_typo():
    assert normalise_sites("81-16e_19_4a") == "81-16e_19-4a"
    assert normalise_sites("50-16e_25-4d_25-4a") == "50-16e_25-4d_25-4a"


@pytest.mark.parametrize(
    "label,n,expected",
    [("16e", 4, (4, 0, 0)), ("50-16e_25-4d_25-4a", 4, (2, 1, 1)), ("66-16e_33-4a", 3, (2, 0, 1)),
     ("16-16e_83-4a", 6, (1, 0, 5)), ("29-16e_71-4a", 7, (2, 0, 5)), ("4d", 2, (0, 2, 0))],
)  # fmt: skip
def test_parse_site_counts(label, n, expected):
    c = parse_site_counts(label, n)
    assert (c["16e"], c["4d"], c["4a"]) == expected and sum(c.values()) == n


def test_formation_energy_matches_author_plot():
    # 12.5% disorder, x = 0.8, 16e/1: the thesis plot shows about -440 meV/f.u.
    ef = formation_energies(np.array([0.8]), np.array([-549.60902]), -432.74634, -574.40971)
    assert ef[0] == pytest.approx(-441.5, abs=0.5)


def test_hull_and_e_above_hull():
    # (0.25, -20) is below the (0,0)-(0.75,-40) tie-line (-13.3 at x=0.25): on the hull.
    x = np.array([0, 0.25, 0.25, 0.5, 0.75, 1])
    ef = np.array([0, -20, 5, 20, -40, 0])
    hx, _ = lower_hull(x, ef)
    assert hx.tolist() == [0, 0.25, 0.75, 1]
    eah = e_above_hull(x, ef)
    assert eah[1] == 0 and eah[4] == 0 and eah[2] == 25 and eah[3] > 0
    # and a point above the tie-line is correctly excluded
    hx2, _ = lower_hull(np.array([0, 0.25, 0.75, 1]), np.array([0, -10, -40, 0]))
    assert hx2.tolist() == [0, 0.75, 1]


def _poscar(n_o):
    sp = ["Li"] * 48 + ["P"] * 8 + ["S"] * (40 - n_o) + ["O"] * n_o + ["Cl"] * 8
    return Structure(Lattice.cubic(20), sp, np.random.default_rng(0).random((104, 3)))


def test_build_mini_tree(tmp_path):
    geo = tmp_path / "GeomOpt"
    (tmp_path / "E.csv").write_text(
        "Path,Energy (eV),\n\n0,-10.0\n\n0.025/16e/1,-11.0,\n0.025/16e/1_again,-11.5,\n"
        "0.025/16e/2,-11.2,\n0.05/50-16e_50-4a,-12.0,\n0.05/16e/9,-12.0,\n\n1,-20.0,\n"
    )
    for rel, n in [("0.025/16e/1.vasp", 1), ("0.025/16e/2/POSCAR", 1), ("0.05/50-16e_50-4a/1.vasp", 2),
                   ("1/1.vasp", 40)]:  # fmt: skip
        p = geo / "OX_in_12.5dis" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _poscar(n).to(filename=str(p), fmt="poscar")
    x0 = tmp_path / "x0" / "POSCAR"
    x0.parent.mkdir()
    _poscar(0).to(filename=str(x0), fmt="poscar")
    good, bad = build(geo, {"12.5": tmp_path / "E.csv"}, {"12.5": x0})
    got = {r.csv_path: r for r in good}
    assert set(got) == {"0", "0.025/16e/1_again", "0.025/16e/2", "0.05/50-16e_50-4a", "1"}
    assert got["0.025/16e/1_again"].energy == -11.5  # rerun wins over the timed-out run
    assert got["0.05/50-16e_50-4a"].site_counts == {"16e": 1, "4d": 0, "4a": 1}
    reasons = {r.csv_path: r.issue for r in bad}
    assert "superseded" in reasons["0.025/16e/1"] and "missing folder" in reasons["0.05/16e/9"]


def test_build_handles_disk_typos_and_poscar_vasp(tmp_path):
    geo = tmp_path / "GeomOpt"
    (tmp_path / "E.csv").write_text(
        "Path,Energy (eV),\n0,-10.0\n0.025/81-16e_19_4a/1,-11.0,\n0.025/16e/3,-11.1,\n1,-20.0,\n"
    )
    for rel, n in [
        ("0.025/81-16e_19_4a/1.vasp", 1),
        ("0.025/16e/3/POSCAR.vasp", 1),
        ("1/1.vasp", 40),
    ]:
        p = geo / "OX_in_62.5dis" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _poscar(n).to(filename=str(p), fmt="poscar")
    x0 = tmp_path / "x0.vasp"
    _poscar(0).to(filename=str(x0), fmt="poscar")
    good, bad = build(geo, {"62.5": tmp_path / "E.csv"}, {"62.5": x0})
    assert not bad, [(r.csv_path, r.issue) for r in bad]
    assert {r.csv_path for r in good} == {"0", "0.025/81-16e_19_4a/1", "0.025/16e/3", "1"}
