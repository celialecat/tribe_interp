"""Model definitions. Importing this module requires PyTorch (optional dep).

Use ``from tribe_interp.models import TribeEncoder`` only in a torch-enabled
environment; the scientific toolbox does not depend on it.
"""

try:  # pragma: no cover - import guard
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

if _HAS_TORCH:
    from .tribe_model import TribeConfig, TribeEncoder

    __all__ = ["TribeConfig", "TribeEncoder"]
else:  # pragma: no cover
    __all__ = []
