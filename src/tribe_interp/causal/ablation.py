"""Representation-level ablation for causal tests.

These operate directly on cached activation matrices (model-agnostic), which is
sufficient when the downstream readout is linear (as in TRIBE). For ablations
*inside* the transformer (path patching, attention-head ablation) use the
``models`` module hooks / nnsight; this module covers the residual-stream
direction ablations that the geometry analyses motivate.

Ablation modes
--------------
* ``zero``     : set selected dimensions to 0.
* ``mean``     : replace selected dimensions by their dataset mean.
* ``resample`` : replace selected dimensions by values drawn (shuffled) from
  other samples -- the recommended control because it preserves the marginal
  distribution while destroying the alignment with the target.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def ablate_dimensions(
    X: ArrayLike,
    dims: ArrayLike,
    mode: str = "resample",
    seed: int = 0,
) -> ArrayLike:
    """Return a copy of ``X`` with ``dims`` ablated according to ``mode``."""
    X = np.array(X, dtype=float, copy=True)
    dims = np.asarray(dims, dtype=int)
    if mode == "zero":
        X[:, dims] = 0.0
    elif mode == "mean":
        X[:, dims] = X[:, dims].mean(axis=0, keepdims=True)
    elif mode == "resample":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(X.shape[0])
        X[:, dims] = X[perm][:, dims]
    else:
        raise ValueError(f"unknown ablation mode: {mode}")
    return X


def ablation_effect(
    X: ArrayLike,
    readout,
    y: ArrayLike,
    dims: ArrayLike,
    score_fn,
    mode: str = "resample",
    seed: int = 0,
) -> dict:
    """Effect of ablating ``dims`` on a readout's predictive score.

    ``readout`` is any fitted object with ``.predict(X)``. ``score_fn(y_true,
    y_pred) -> float``. Returns intact/ablated scores and their difference
    (positive => ablation hurt prediction => the dimensions were causally
    relevant for ``y``).
    """
    intact = score_fn(y, readout.predict(X))
    Xa = ablate_dimensions(X, dims, mode=mode, seed=seed)
    ablated = score_fn(y, readout.predict(Xa))
    return {"intact": float(intact), "ablated": float(ablated), "delta": float(intact - ablated)}
