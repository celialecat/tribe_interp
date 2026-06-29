"""Torch Dataset wrapping the synthetic arrays for the training loop."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .synthetic import make_synthetic_tribe_arrays


class SyntheticTribeDataset(Dataset):
    """Chunks the synthetic time series into fixed-length windows per subject."""

    def __init__(
        self,
        n_time: int = 400,
        window: int = 20,
        modality_dims: dict | None = None,
        n_parcels: int = 1000,
        n_subjects: int = 4,
        seed: int = 0,
    ):
        self.window = window
        arrays = make_synthetic_tribe_arrays(
            n_time=n_time,
            modality_dims=modality_dims,
            n_parcels=n_parcels,
            n_subjects=n_subjects,
            seed=seed,
        )
        self.features = arrays["features"]
        self.bold = arrays["bold"]
        self.n_subjects = n_subjects
        self.n_windows = n_time // window
        self.index = [(s, w) for s in range(n_subjects) for w in range(self.n_windows)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, w = self.index[i]
        sl = slice(w * self.window, (w + 1) * self.window)
        feats = {m: torch.as_tensor(v[sl]).float() for m, v in self.features.items()}
        bold = torch.as_tensor(self.bold[s][sl]).float()
        return {"features": feats, "subject_id": int(s), "bold": bold}
