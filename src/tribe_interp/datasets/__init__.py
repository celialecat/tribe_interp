from .synthetic import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
    make_synthetic_tribe_arrays,
)

__all__ = [
    "make_factorized_representation",
    "make_nonlinear_mixed_representation",
    "make_synthetic_tribe_arrays",
]

# Torch dataset is optional.
try:  # pragma: no cover
    import torch  # noqa: F401

    from .synthetic_torch import SyntheticTribeDataset  # noqa: F401

    __all__.append("SyntheticTribeDataset")
except ImportError:  # pragma: no cover
    pass
