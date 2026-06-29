"""A faithful, compact re-implementation of the TRIBE fusion architecture.

Follows the description in d'Ascoli et al. (2025, arXiv:2507.22229): frozen
foundation encoders (text: Llama-3.2-3B, audio: Wav2Vec-BERT-2.0, video:
V-JEPA 2) provide per-timestep features; a *shallow* transformer (8 layers,
d_model=1024) fuses the three modality tokens over time; a subject-conditioned
linear readout maps the fused residual stream to 1000 Schaefer parcels.

This module implements the *trainable head* (the only part TRIBE learns) plus
the subject conditioning and modality dropout. Frozen-encoder feature
extraction lives in ``datasets`` (and is mocked for the synthetic pipeline).

Design choices made explicit (see docs/notes): the head is intentionally small,
so the residual stream ``P_fus`` is the object of study. Hooks expose per-layer
activations for the geometry analyses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class TribeConfig:
    d_model: int = 1024
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 4096
    dropout: float = 0.1
    n_parcels: int = 1000
    n_subjects: int = 4
    n_modalities: int = 3
    modality_dims: dict = field(
        default_factory=lambda: {"text": 3072, "audio": 1024, "video": 1408}
    )
    modality_order: tuple = ("text", "audio", "video")
    modality_dropout: float = 0.2
    max_time: int = 512


class TribeEncoder(nn.Module):
    """Trainable TRIBE head: modality projections + temporal transformer + readout."""

    def __init__(self, cfg: TribeConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.ModuleDict(
            {m: nn.Linear(cfg.modality_dims[m], cfg.d_model) for m in cfg.modality_order}
        )
        self.modality_embed = nn.Parameter(torch.randn(cfg.n_modalities, cfg.d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(cfg.max_time, cfg.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.subject_embed = nn.Embedding(cfg.n_subjects, cfg.d_model)
        # subject-conditioned readout: a shared readout modulated by subject gain/bias
        self.readout = nn.Linear(cfg.d_model, cfg.n_parcels)
        self.subject_gain = nn.Embedding(cfg.n_subjects, cfg.d_model)
        self.subject_bias = nn.Embedding(cfg.n_subjects, cfg.n_parcels)
        nn.init.ones_(self.subject_gain.weight)
        nn.init.zeros_(self.subject_bias.weight)

        self._cached_activations: dict[int, torch.Tensor] = {}
        self._hook_handles: list = []

    # ------------------------------------------------------------------ hooks
    def enable_activation_cache(self) -> None:
        """Register forward hooks caching each transformer layer's output (P_fus)."""
        self.clear_hooks()
        for i, blk in enumerate(self.transformer.layers):
            def make_hook(idx):
                def hook(_module, _inp, out):
                    self._cached_activations[idx] = out.detach()
                return hook
            self._hook_handles.append(blk.register_forward_hook(make_hook(i)))

    def clear_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []
        self._cached_activations = {}

    @property
    def cached_activations(self) -> dict[int, torch.Tensor]:
        return self._cached_activations

    # --------------------------------------------------------------- forward
    def fuse(
        self,
        features: dict[str, torch.Tensor],
        modality_mask: dict[str, bool] | None = None,
    ) -> torch.Tensor:
        """Project + tag modalities and run the temporal transformer.

        ``features[m]`` : (batch, time, modality_dim[m]). Returns the fused
        residual stream summed over modality tokens: (batch, time, d_model).
        ``modality_mask`` allows zeroing out a modality (for modality-dropout
        training and for causal multimodal ablations).
        """
        cfg = self.cfg
        toks = []
        for j, m in enumerate(cfg.modality_order):
            x = self.proj[m](features[m])  # (b, t, d)
            if modality_mask is not None and not modality_mask.get(m, True):
                x = torch.zeros_like(x)
            x = x + self.modality_embed[j]
            toks.append(x)
        # (b, t, n_mod, d) -> interleave modality tokens along sequence
        b, t, d = toks[0].shape
        stacked = torch.stack(toks, dim=2)  # (b, t, n_mod, d)
        seq = stacked.reshape(b, t * cfg.n_modalities, d)
        # positional embedding per time step, repeated across modalities
        pos = self.pos_embed[:t].repeat_interleave(cfg.n_modalities, dim=0)
        seq = seq + pos.unsqueeze(0)
        fused = self.transformer(seq)  # (b, t*n_mod, d)
        fused = fused.reshape(b, t, cfg.n_modalities, d).sum(dim=2)  # combine modality tokens
        return fused

    def forward(
        self,
        features: dict[str, torch.Tensor],
        subject_id: torch.Tensor,
        modality_mask: dict[str, bool] | None = None,
        training_dropout: bool = False,
    ) -> torch.Tensor:
        """Predict BOLD (batch, time, n_parcels)."""
        if training_dropout and modality_mask is None:
            modality_mask = self._sample_modality_dropout()
        fused = self.fuse(features, modality_mask=modality_mask)
        fused = fused + self.subject_embed(subject_id)[:, None, :]
        gain = self.subject_gain(subject_id)[:, None, :]
        bias = self.subject_bias(subject_id)[:, None, :]
        bold = self.readout(fused * gain) + bias
        return bold

    def _sample_modality_dropout(self) -> dict[str, bool]:
        mask = {}
        keep_any = False
        for m in self.cfg.modality_order:
            keep = torch.rand(1).item() > self.cfg.modality_dropout
            mask[m] = keep
            keep_any = keep_any or keep
        if not keep_any:  # never drop all modalities
            mask[self.cfg.modality_order[0]] = True
        return mask
