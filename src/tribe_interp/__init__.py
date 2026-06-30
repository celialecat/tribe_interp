"""tribe_interp: a virtual-laboratory framework for testing computational theories of the cortex.

The package is intentionally organised so that the *scientific toolbox*
(``geometry``, ``abstraction``, ``mixed_selectivity``, ``manifolds``,
``statistics``) is pure NumPy/SciPy/scikit-learn and therefore runnable and
testable without GPUs, PyTorch, or the (large, access-controlled) CNeuroMod
fMRI data. PyTorch is only required for the ``models``/``tribe`` modules.

See ``docs/`` for the scientific rationale and ``experiments/`` for the
reproducible analysis pipelines.
"""

__version__ = "0.1.0"

# Three representation populations analysed throughout the project (see docs).
P_ENC = "P_enc"  # frozen foundation-model activations (Llama / Wav2Vec-BERT / V-JEPA)
P_FUS = "P_fus"  # residual stream of the TRIBE fusion transformer
P_BOLD = "P_bold"  # predicted BOLD over 1000 Schaefer parcels

REPRESENTATION_POPULATIONS = (P_ENC, P_FUS, P_BOLD)

# Generic backend interface (TRIBE is the first of many brain-encoder backends).
from .backends import (  # noqa: E402
    BrainEncoderBackend,
    RepresentationBundle,
    available_backends,
    get_backend,
    list_backends,
)

__all__ = [
    "P_ENC",
    "P_FUS",
    "P_BOLD",
    "REPRESENTATION_POPULATIONS",
    "BrainEncoderBackend",
    "RepresentationBundle",
    "get_backend",
    "list_backends",
    "available_backends",
]
