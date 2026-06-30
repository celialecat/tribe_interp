"""Registry of brain-encoding backends.

Backends register themselves via the :func:`register_backend` decorator and are
retrieved by name with :func:`get_backend`. Listing the registry gives a map of
the model zoo and the *objectives* it spans -- the substrate for the
inverse-normative programme (Dossier 3, VI.6).
"""

from __future__ import annotations

from .base import BrainEncoderBackend

_REGISTRY: dict[str, type[BrainEncoderBackend]] = {}


def register_backend(cls: type[BrainEncoderBackend]) -> type[BrainEncoderBackend]:
    """Class decorator registering a backend under its ``name`` attribute."""
    name = getattr(cls, "name", None)
    if not name or name == "abstract":
        raise ValueError(f"Backend {cls!r} must define a unique 'name' class attribute")
    if name in _REGISTRY:
        raise ValueError(f"Backend name {name!r} already registered by {_REGISTRY[name]!r}")
    _REGISTRY[name] = cls
    return cls


def get_backend(name: str, **kwargs) -> BrainEncoderBackend:
    """Instantiate a registered backend by name."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown backend {name!r}. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_backends() -> dict[str, dict]:
    """Return ``{name: describe()}`` for every registered backend."""
    return {name: cls().describe() for name, cls in sorted(_REGISTRY.items())}


def available_backends() -> list[str]:
    """Names of backends that can currently run (not roadmap stubs)."""
    return [name for name, cls in sorted(_REGISTRY.items()) if cls.available]
