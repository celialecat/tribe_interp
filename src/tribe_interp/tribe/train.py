"""Reference training loop for the TRIBE head.

Runnable end-to-end on the synthetic dataset (no GPU / no CNeuroMod needed) so
that the whole pipeline is testable. For real experiments, point the dataset at
extracted CNeuroMod features (see ``datasets``) and scale ``TrainConfig``.

The loss is the standard encoding objective: mean-squared error between
predicted and measured BOLD, optionally evaluated as parcelwise Pearson r.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cpu"
    log_every: int = 10


def parcelwise_pearson(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson r per parcel between (n, time, parcels) prediction and target."""
    p = pred.reshape(-1, pred.shape[-1])
    t = target.reshape(-1, target.shape[-1])
    p = p - p.mean(0, keepdims=True)
    t = t - t.mean(0, keepdims=True)
    num = (p * t).sum(0)
    den = np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0))
    return np.where(den > 0, num / den, 0.0)


def train_tribe(model, dataset, cfg: TrainConfig):
    """Minimal training loop. ``dataset`` yields dicts with ``features``,
    ``subject_id``, ``bold``. Returns the trained model and a history dict."""
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate)

    history = {"loss": []}
    model.train()
    for epoch in range(cfg.epochs):
        epoch_losses = []
        for batch in loader:
            feats = {k: v.to(device) for k, v in batch["features"].items()}
            subj = batch["subject_id"].to(device)
            bold = batch["bold"].to(device)
            pred = model(feats, subj, training_dropout=True)
            loss = loss_fn(pred, bold)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            epoch_losses.append(loss.item())
        history["loss"].append(float(np.mean(epoch_losses)))
    return model, history


def _collate(items):
    import torch

    feats = {}
    for m in items[0]["features"]:
        feats[m] = torch.stack([torch.as_tensor(it["features"][m]) for it in items]).float()
    subj = torch.as_tensor([it["subject_id"] for it in items]).long()
    bold = torch.stack([torch.as_tensor(it["bold"]) for it in items]).float()
    return {"features": feats, "subject_id": subj, "bold": bold}
