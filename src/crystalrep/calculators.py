"""ASE calculators for the universal MLIPs (Module 3b). Imports happen inside each builder,
so this module can be imported in any environment."""

from __future__ import annotations

from typing import Any


def build_calculator(kind: str, params: dict[str, Any], device: str = "cpu"):
    if kind == "mace":
        from mace.calculators import mace_mp

        return mace_mp(
            model=params.get("model", "small"),
            device=device,
            default_dtype=params.get("default_dtype", "float64"),
        )
    if kind == "chgnet":
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator

        model = CHGNet.load(
            model_name=params.get("model_name", "0.3.0"), use_device=device, verbose=False
        )
        return CHGNetCalculator(model=model, use_device=device)
    if kind == "orb":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        loader = getattr(pretrained, params.get("checkpoint", "orb_v3_conservative_inf_omat"))
        # compile=False: on CPU torch.compile keeps recompiling as graph sizes change during a
        # relaxation (hits the recompile limit) and ends up slower than eager mode.
        model, adapter = loader(
            device=device, precision=params.get("precision", "float32-high"), compile=False
        )
        return ORBCalculator(
            model,
            adapter,
            edge_method="knn_scipy",
            max_num_neighbors=params.get("max_num_neighbors"),  # None = model default (120)
            device=device,
        )
    raise ValueError(f"unknown calculator kind {kind!r}")
