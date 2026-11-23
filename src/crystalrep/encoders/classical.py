"""Classical (non-learned) baselines. A learned representation has to beat these to matter.

soap_geom : SOAP with every atom relabelled to one species -> pure local *geometry*,
            fixed size regardless of chemistry (full multi-species SOAP over ~85 elements
            would have hundreds of thousands of dimensions).
magpie    : Magpie elemental-property statistics -> pure *composition*.
Together they split "structure" and "chemistry", which is useful when reading probe results.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .base import Encoder

_DUMMY_SPECIES = "Si"


class SoapGeomEncoder(Encoder):
    name = "soap_geom"
    package = "dscribe"

    def load(self) -> None:
        from dscribe.descriptors import SOAP

        self.soap = SOAP(
            species=[_DUMMY_SPECIES],
            r_cut=self.params.get("r_cut", 5.0),
            n_max=self.params.get("n_max", 8),
            l_max=self.params.get("l_max", 6),
            sigma=self.params.get("sigma", 0.5),
            periodic=True,
            sparse=False,
        )

    def atom_features(self, structure: Structure) -> np.ndarray:
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.set_chemical_symbols([_DUMMY_SPECIES] * len(atoms))
        return self.soap.create(atoms)


class MagpieEncoder(Encoder):
    name = "magpie"
    package = "matminer"

    def load(self) -> None:
        from matminer.featurizers.composition import ElementProperty

        self.featurizer = ElementProperty.from_preset(
            self.params.get("preset", "magpie"), impute_nan=True
        )

    def embed(self, structure: Structure) -> dict[str, np.ndarray]:
        self.ensure_loaded()
        vec = np.asarray(self.featurizer.featurize(structure.composition), dtype=np.float64)
        return {"mean": vec}
