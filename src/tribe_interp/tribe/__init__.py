"""TRIBE-specific glue: training loop, feature extraction registry, checkpoints.

Kept thin on purpose -- the architecture lives in ``models`` and the analyses in
the scientific-toolbox subpackages. See ``train.py`` for the reference training
loop (runnable on synthetic data; swap the dataset for real CNeuroMod features).
"""

from .train import TrainConfig, train_tribe

__all__ = ["TrainConfig", "train_tribe"]
