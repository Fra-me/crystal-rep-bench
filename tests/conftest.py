import pytest
from pymatgen.core import Lattice, Structure


@pytest.fixture
def nacl() -> Structure:
    s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    return s


@pytest.fixture
def li3ps4() -> Structure:
    # Small made-up Li-P-S cell: only used as a multi-element input, not physically meaningful.
    return Structure(
        Lattice.orthorhombic(6.0, 7.0, 8.0),
        ["Li", "Li", "Li", "P", "S", "S", "S", "S"],
        [
            [0, 0, 0],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0.25, 0.25, 0.25],
            [0.4, 0.25, 0.25],
            [0.1, 0.25, 0.25],
            [0.25, 0.4, 0.25],
            [0.25, 0.25, 0.42],
        ],
    )
