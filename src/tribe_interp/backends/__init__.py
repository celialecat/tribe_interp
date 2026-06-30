"""Brain-encoding backends -- the generic model interface of the platform.

``tribe_interp`` is not TRIBE-specific: every brain-encoding model is wrapped as
a :class:`BrainEncoderBackend` exposing its representations as a
:class:`RepresentationBundle`, so the scientific toolbox runs uniformly across
models. TRIBE is the first backend; BrainLM / MindEye / MIRAGE / Neuroformer /
fMRI-LM are registered as roadmap stubs spanning different normative objectives
(substrate for the inverse-normative programme, Dossier 3 VI.6).

This package is pure-NumPy and importable without torch.
"""

from . import stubs, tribe  # noqa: F401  (side-effecting: backends self-register)
from .base import BrainEncoderBackend, RepresentationBundle
from .registry import (
    available_backends,
    get_backend,
    list_backends,
    register_backend,
)

__all__ = [
    "BrainEncoderBackend",
    "RepresentationBundle",
    "register_backend",
    "get_backend",
    "list_backends",
    "available_backends",
]
