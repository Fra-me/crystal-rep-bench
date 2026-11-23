import numpy as np
import pytest

from crystalrep.encoders import REGISTRY, build_encoder, pool_atom_features
from crystalrep.encoders.base import Encoder


def test_pooling_shapes_and_values():
    feats = np.array([[1.0, 2.0], [3.0, 6.0]])
    out = pool_atom_features(feats)
    np.testing.assert_allclose(out["mean"], [2.0, 4.0])
    np.testing.assert_allclose(out["std"], [1.0, 2.0])


def test_pooling_flattens_layer_axis():
    feats = np.ones((5, 3, 4))  # (atoms, layers, features), as some MLIPs return
    assert pool_atom_features(feats)["mean"].shape == (12,)


class _Dummy(Encoder):
    name = "dummy"

    def load(self):
        pass

    def atom_features(self, structure):
        return np.array([[site.specie.Z, site.coords[0]] for site in structure])


def test_cache_key_depends_on_params_not_device():
    a = _Dummy(device="cpu", r=1)
    b = _Dummy(device="mps", r=1)
    c = _Dummy(device="cpu", r=2)
    assert a.cache_key() == b.cache_key() != c.cache_key()


def test_dummy_embed_is_size_invariant(nacl):
    enc = _Dummy()
    big = nacl.copy()
    big.make_supercell([2, 1, 1])
    # Mean-pooled Z is identical for a cell and its supercell.
    assert enc.embed(nacl)["mean"][0] == pytest.approx(enc.embed(big)["mean"][0])


def test_registry_matches_config():
    from crystalrep.config import encoder_config

    assert set(encoder_config()) == set(REGISTRY)


def test_soap_geom(nacl, li3ps4):
    pytest.importorskip("dscribe")
    enc = build_encoder("soap_geom")
    a, b = enc.embed(nacl), enc.embed(li3ps4)
    assert a["mean"].shape == b["mean"].shape  # chemistry-independent size
    assert np.all(np.isfinite(a["mean"]))


def test_soap_geom_ignores_species(nacl):
    pytest.importorskip("dscribe")
    enc = build_encoder("soap_geom")
    kcl = nacl.copy()
    kcl.replace_species({"Na": "K"})
    np.testing.assert_allclose(enc.embed(nacl)["mean"], enc.embed(kcl)["mean"])
