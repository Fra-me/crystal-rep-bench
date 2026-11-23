"""Encoder registry: config name -> encoder class. See configs/encoders.yaml."""

from __future__ import annotations

from typing import Any

from .base import Encoder, pool_atom_features
from .classical import MagpieEncoder, SoapGeomEncoder
from .mlip import ChgnetEncoder, MaceEncoder, OrbEncoder

REGISTRY: dict[str, type[Encoder]] = {
    "mace_mp_small": MaceEncoder,
    "chgnet": ChgnetEncoder,
    "orb_v3_direct_omat": OrbEncoder,
    "soap_geom": SoapGeomEncoder,
    "magpie": MagpieEncoder,
}


def build_encoder(name: str, device: str = "cpu", params: dict[str, Any] | None = None) -> Encoder:
    if params is None:
        from ..config import encoder_config

        params = encoder_config()[name]["params"]
    enc = REGISTRY[name](device=device, **params)
    enc.name = name  # cache keys use the config name, not the class default
    return enc


__all__ = ["REGISTRY", "Encoder", "build_encoder", "pool_atom_features"]
