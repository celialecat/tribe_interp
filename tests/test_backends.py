"""Tests for the generic brain-encoder backend interface."""

import numpy as np
import pytest

from tribe_interp import get_backend, list_backends
from tribe_interp.backends import RepresentationBundle, available_backends


def test_registry_lists_tribe_and_roadmap_stubs():
    backends = list_backends()
    assert "tribe" in backends
    # roadmap stubs are registered with metadata but not available
    for name in ("brainlm", "mindeye", "mirage", "neuroformer", "fmri_lm"):
        assert name in backends
        assert backends[name]["available"] is False
    assert "tribe" in available_backends()
    assert "brainlm" not in available_backends()


def test_roadmap_backends_span_distinct_objectives():
    # the inverse-normative programme needs the zoo to span the objective space
    objectives = {meta["objective"] for meta in list_backends().values()}
    assert len(objectives) >= 4


def test_tribe_backend_extracts_three_distinct_populations():
    backend = get_backend("tribe")
    bundle = backend.extract(regime="factorized", n_features=32, seed=0)
    assert isinstance(bundle, RepresentationBundle)
    assert set(bundle.names()) == {"P_enc", "P_fus", "P_bold"}
    # populations have different dimensionalities (E1: not the same object)
    assert bundle["P_enc"].shape[1] != bundle["P_fus"].shape[1]
    assert bundle["P_bold"].shape[1] == bundle.meta["n_parcels"]
    # all share the same number of samples and a condition label
    n = bundle["P_fus"].shape[0]
    assert bundle["P_enc"].shape[0] == n == bundle["P_bold"].shape[0]
    assert bundle.conditions.shape[0] == n


def test_tribe_regimes_change_geometry():
    # factorized -> compact (low PR); mixed -> high-dimensional (high PR)
    from tribe_interp.geometry import eigenspectrum, participation_ratio

    fac = get_backend("tribe").extract(regime="factorized", n_features=64, seed=1)["P_fus"]
    mix = get_backend("tribe").extract(regime="mixed", n_features=64, seed=1)["P_fus"]
    pr_fac = participation_ratio(eigvals=eigenspectrum(fac))
    pr_mix = participation_ratio(eigvals=eigenspectrum(mix))
    assert pr_mix > pr_fac


def test_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_backend("does_not_exist")


def test_roadmap_backend_extract_not_implemented():
    with pytest.raises(NotImplementedError):
        get_backend("brainlm").extract()


def test_bundle_indexing_and_contains():
    bundle = RepresentationBundle(populations={"P_fus": np.zeros((4, 3))})
    assert "P_fus" in bundle
    assert bundle["P_fus"].shape == (4, 3)
