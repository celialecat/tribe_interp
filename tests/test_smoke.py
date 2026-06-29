import numpy as np
import pytest

from tribe_interp.causal import ablate_dimensions, ablation_effect
from tribe_interp.datasets import make_synthetic_tribe_arrays
from tribe_interp.manifolds import manifold_alignment, procrustes_distance


def test_synthetic_tribe_arrays_shapes():
    arr = make_synthetic_tribe_arrays(n_time=100, n_parcels=50, n_subjects=2)
    assert arr["features"]["audio"].shape == (100, 1024)
    assert arr["bold"][0].shape == (100, 50)
    assert arr["latent"].shape[0] == 100


def test_ablation_resample_changes_only_selected_dims():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 10))
    Xa = ablate_dimensions(X, [0, 1], mode="zero")
    assert np.allclose(Xa[:, 2:], X[:, 2:])
    assert np.allclose(Xa[:, :2], 0)


def test_ablation_effect_detects_relevant_dims():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 8))
    y = 3 * X[:, 0] + rng.standard_normal(500) * 0.1
    readout = Ridge(alpha=0.1).fit(X, y)

    def r2(yt, yp):
        return 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)

    eff_relevant = ablation_effect(X, readout, y, [0], r2, mode="resample", seed=0)
    eff_irrelevant = ablation_effect(X, readout, y, [5], r2, mode="resample", seed=0)
    assert eff_relevant["delta"] > eff_irrelevant["delta"]


def test_manifold_alignment_identical():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 12))
    assert procrustes_distance(X, X) < 1e-9
    out = manifold_alignment(X, X, n_components=5)
    assert out["alignment"] > 0.99


@pytest.mark.skipif(
    pytest.importorskip("torch", reason="torch not installed") is None, reason="no torch"
)
def test_tribe_model_forward_shapes():
    import torch

    from tribe_interp.models import TribeConfig, TribeEncoder

    cfg = TribeConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, n_parcels=20,
                      n_subjects=2, modality_dims={"text": 30, "audio": 16, "video": 18},
                      max_time=10)
    model = TribeEncoder(cfg)
    feats = {m: torch.randn(2, 8, d) for m, d in cfg.modality_dims.items()}
    subj = torch.tensor([0, 1])
    out = model(feats, subj)
    assert out.shape == (2, 8, 20)
