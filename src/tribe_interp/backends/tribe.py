"""TRIBE backend -- the first (reference) brain-encoder backend.

TRIBE v2 (Meta) is a trimodal brain encoder: frozen foundation encoders
(Llama-3.2-3B / Wav2Vec-BERT-2.0 / V-JEPA 2) feed a small trained 8-layer fusion
transformer whose linear, subject-conditioned readout predicts 1000 Schaefer
parcels. It exposes three populations (epistemic guard E1):

* ``P_enc`` -- frozen encoder activations (not learned),
* ``P_fus`` -- fusion residual stream (learned; the object of study),
* ``P_bold`` -- predicted parcels (linear image of ``P_fus``).

This backend has two extraction paths:

* a **synthetic path** (default, pure NumPy, CPU) that produces the three
  populations with *known* geometry so the whole analysis pipeline runs and is
  unit-tested without torch, real weights or CNeuroMod;
* a **model path** (optional, requires the torch extra and a trained
  :class:`~tribe_interp.models.tribe_model.TribeEncoder`) that reads real
  activations through the model's activation-cache hooks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..datasets.synthetic import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
)
from .base import BrainEncoderBackend, RepresentationBundle
from .registry import register_backend


@register_backend
class TribeBackend(BrainEncoderBackend):
    name = "tribe"
    objective = "multimodal_predictive"
    modalities = ("text", "audio", "video")
    populations = ("P_enc", "P_fus", "P_bold")
    available = True
    description = (
        "Meta TRIBE v2: frozen trimodal encoders + 8-layer fusion transformer + "
        "subject-conditioned linear readout to 1000 Schaefer parcels."
    )

    def __init__(self, model: Any = None) -> None:
        # Optional trained TribeEncoder (torch). When None, use the synthetic path.
        self.model = model

    def extract(
        self,
        inputs: Any = None,
        *,
        regime: str = "factorized",
        n_factors: int = 3,
        n_features: int = 64,
        n_trials_per_condition: int = 50,
        noise: float = 0.4,
        n_parcels: int = 200,
        seed: int = 0,
        **kwargs: Any,
    ) -> RepresentationBundle:
        """Extract the three populations.

        With no trained model, synthesises ``P_enc`` / ``P_fus`` / ``P_bold`` with
        a controlled geometry (``regime`` = ``"factorized"`` -> high CCGP, or
        ``"mixed"`` -> high shattering dimensionality), so downstream analyses run
        on ground truth. ``P_bold`` is a *linear* image of ``P_fus`` (guard E1).
        """
        if self.model is not None:  # pragma: no cover - requires torch + weights
            raise NotImplementedError(
                "Real-model extraction requires a trained TribeEncoder and cached "
                "features; use models.TribeEncoder.enable_activation_cache(). "
                "Not exercised in the synthetic test path."
            )

        rng = np.random.default_rng(seed)
        if regime == "factorized":
            p_fus, conditions, _codes = make_factorized_representation(
                n_factors=n_factors,
                n_features=n_features,
                n_trials_per_condition=n_trials_per_condition,
                noise=noise,
                seed=seed,
            )
        elif regime == "mixed":
            p_fus, conditions, _codes = make_nonlinear_mixed_representation(
                n_factors=n_factors,
                n_features=n_features,
                n_trials_per_condition=n_trials_per_condition,
                noise=noise,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown regime {regime!r}; use 'factorized' or 'mixed'")

        n_samples = p_fus.shape[0]
        # P_enc: a higher-dimensional 'frozen' space that P_fus is a (noated) read of.
        enc_dim = n_features * 2
        mix = rng.standard_normal((n_features, enc_dim))
        p_enc = p_fus @ mix + rng.standard_normal((n_samples, enc_dim)) * noise
        # P_bold: linear, subject-conditioned readout of P_fus (guard E1).
        readout = rng.standard_normal((n_features, n_parcels))
        p_bold = p_fus @ readout

        return RepresentationBundle(
            populations={"P_enc": p_enc, "P_fus": p_fus, "P_bold": p_bold},
            conditions=conditions,
            meta={
                "backend": self.name,
                "objective": self.objective,
                "regime": regime,
                "synthetic": True,
                "n_parcels": n_parcels,
            },
        )
