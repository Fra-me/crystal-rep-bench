"""Frozen universal MLIPs used as structure encoders.

For each model we take the per-atom invariant features of the message-passing backbone
(what the energy head reads) and pool them over atoms. No weights are updated.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .base import Encoder


def _to_atoms(structure: Structure):
    return AseAtomsAdaptor.get_atoms(structure)


class MaceEncoder(Encoder):
    """MACE-MP-0. Features: invariant node features of all interaction layers, concatenated."""

    name = "mace_mp"
    package = "mace-torch"

    def load(self) -> None:
        from mace.calculators import mace_mp

        self.calc = mace_mp(
            model=self.params.get("model", "small"),
            device=self.device,
            default_dtype=self.params.get("default_dtype", "float32"),
        )

    def atom_features(self, structure: Structure) -> np.ndarray:
        desc = self.calc.get_descriptors(
            _to_atoms(structure),
            invariants_only=True,
            num_layers=self.params.get("num_layers", -1),
        )
        return np.asarray(desc).reshape(len(structure), -1)


class ChgnetEncoder(Encoder):
    """CHGNet. Per-atom features before the last conv layer (CHGNet's own `atom_fea` output),
    plus "native": CHGNet's crystal readout (pooled features after the last conv layer)."""

    name = "chgnet"
    package = "chgnet"

    def load(self) -> None:
        from chgnet.model import CHGNet

        self.model = CHGNet.load(
            model_name=self.params.get("model_name", "0.3.0"), use_device=self.device, verbose=False
        )

    def embed(self, structure: Structure) -> dict[str, np.ndarray]:
        self.ensure_loaded()
        pred = self.model.predict_structure(
            structure, task="e", return_atom_feas=True, return_crystal_feas=True
        )
        from .base import pool_atom_features

        out = pool_atom_features(np.asarray(pred["atom_fea"]))
        out["native"] = np.asarray(pred["crystal_fea"], dtype=np.float64).ravel()
        return out


class OrbEncoder(Encoder):
    """Orb v3 (trained on OMat24, i.e. not on Materials Project). Backbone node features."""

    name = "orb_v3"
    package = "orb-models"

    def load(self) -> None:
        import torch
        from orb_models.forcefield import pretrained

        self._torch = torch
        loader = getattr(pretrained, self.params.get("checkpoint", "orb_v3_direct_20_omat"))
        self.model, self.adapter = loader(
            device=self.device, precision=self.params.get("precision", "float32-high")
        )
        self.model.eval()

    def atom_features(self, structure: Structure) -> np.ndarray:
        graph = self.adapter.from_ase_atoms(
            _to_atoms(structure),
            edge_method=self.params.get("edge_method", "knn_scipy"),
            device=self.device,
        )
        with self._torch.no_grad():
            out = self.model.model(graph)  # backbone only: skip the energy/force heads
        return out["node_features"].detach().cpu().numpy()
