"""Model-agnostic interface for brain-encoding backends.

This is the core abstraction that makes ``tribe_interp`` a *platform* rather than
a TRIBE-specific project. Any brain-encoding model (TRIBE, BrainLM, MindEye,
MIRAGE, Neuroformer, fMRI-LM, ...) is wrapped as a :class:`BrainEncoderBackend`
that exposes its representations in a standard form -- a :class:`RepresentationBundle`
carrying the named representation *populations* (e.g. ``P_enc`` / ``P_fus`` /
``P_bold`` for TRIBE).

The scientific toolbox (``geometry``, ``abstraction``, ``multimodal``, ...) then
operates uniformly on those arrays, independently of which model produced them.
This is what enables the *inverse normative* programme (Dossier 3, Partie VI.6):
sweep a family of backends trained under different objectives and ask which
objective the cortical geometry identifies.

The base module is **pure-Python / NumPy** and never imports torch, so the whole
platform remains importable and testable without heavy dependencies. Concrete
backends declare their optional requirements themselves.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RepresentationBundle:
    """Standardised container for the representations extracted from a backend.

    Parameters
    ----------
    populations:
        Mapping ``name -> array (n_samples, n_features)``. The *epistemic guard
        E1* lives here: each population is kept explicitly separate and named
        (for TRIBE: ``"P_enc"`` frozen, ``"P_fus"`` learned, ``"P_bold"`` readout).
    conditions:
        Optional integer condition label per sample (for CCGP / shattering /
        RSA). ``None`` when not applicable.
    layers:
        Optional mapping ``population -> list of per-layer arrays`` for
        layerwise (hierarchy) analyses. ``None`` when the backend has no depth
        notion exposed.
    meta:
        Free-form provenance (model name, objective, modality set, subject id,
        stimulus id, OOD flag, ...).
    """

    populations: dict[str, np.ndarray]
    conditions: np.ndarray | None = None
    layers: dict[str, list[np.ndarray]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.populations[key]

    def __contains__(self, key: str) -> bool:
        return key in self.populations

    def names(self) -> list[str]:
        return list(self.populations.keys())


class BrainEncoderBackend(ABC):
    """Abstract base class every brain-encoding backend implements.

    Concrete subclasses set the class attributes below and implement
    :meth:`extract`. The attributes are deliberately declarative so the registry
    can describe the whole model zoo (and its *objectives*) without importing any
    heavy dependency -- essential for the inverse-normative sweep.
    """

    #: Short unique identifier, e.g. ``"tribe"``.
    name: str = "abstract"
    #: Normative objective the model is trained under. Used by the
    #: inverse-normative programme to index the objective space, e.g.
    #: ``"multimodal_predictive"``, ``"masked_reconstruction"``, ``"generative"``.
    objective: str = "unspecified"
    #: Input modalities consumed, e.g. ``("text", "audio", "video")``.
    modalities: tuple[str, ...] = ()
    #: Representation populations exposed, e.g. ``("P_enc", "P_fus", "P_bold")``.
    populations: tuple[str, ...] = ()
    #: Whether the backend can currently run (False for roadmap stubs).
    available: bool = True
    #: One-line human description.
    description: str = ""

    @abstractmethod
    def extract(self, inputs: Any = None, **kwargs: Any) -> RepresentationBundle:
        """Return a :class:`RepresentationBundle` for the given inputs.

        ``inputs`` is backend-specific (raw stimuli, precomputed features, a
        synthetic spec, ...). Implementations that cannot yet run should raise
        :class:`NotImplementedError` and set ``available = False``.
        """
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Static metadata describing the backend (for registry listing / docs)."""
        return {
            "name": self.name,
            "objective": self.objective,
            "modalities": list(self.modalities),
            "populations": list(self.populations),
            "available": self.available,
            "description": self.description,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        status = "available" if self.available else "stub"
        return f"<BrainEncoderBackend {self.name!r} objective={self.objective!r} ({status})>"
