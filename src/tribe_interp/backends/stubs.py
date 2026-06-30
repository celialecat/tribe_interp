"""Roadmap backends (not yet runnable).

These register *metadata only* so the registry maps the model zoo and the
objective space it spans (Dossier 3, VI.6 -- inverse normative neuroscience).
Each is a planned integration; implementing one means subclassing
:class:`BrainEncoderBackend` and providing :meth:`extract` returning a
:class:`RepresentationBundle` with this backend's named populations.

The point of declaring them now is architectural: it forces every analysis,
config and experiment to be written against the generic interface rather than
TRIBE specifics. Crucially, the backends span *different normative objectives*,
which is exactly what the inverse-normative programme needs.
"""

from __future__ import annotations

from typing import Any

from .base import BrainEncoderBackend, RepresentationBundle
from .registry import register_backend


class _RoadmapBackend(BrainEncoderBackend):
    available = False

    def extract(self, inputs: Any = None, **kwargs: Any) -> RepresentationBundle:
        raise NotImplementedError(
            f"Backend {self.name!r} is a roadmap stub (objective={self.objective!r}). "
            "Implement extract() to integrate it; see backends/tribe.py for the pattern."
        )


@register_backend
class BrainLMBackend(_RoadmapBackend):
    name = "brainlm"
    objective = "masked_reconstruction"  # self-supervised fMRI dynamics
    modalities = ("fmri",)
    populations = ("P_enc", "P_latent", "P_bold")
    description = "BrainLM: masked autoencoding foundation model of fMRI time series."


@register_backend
class MindEyeBackend(_RoadmapBackend):
    name = "mindeye"
    objective = "generative_reconstruction"  # fMRI -> image reconstruction/retrieval
    modalities = ("fmri", "video")
    populations = ("P_bold", "P_latent", "P_recon")
    description = "MindEye: fMRI-to-image reconstruction/retrieval via diffusion priors."


@register_backend
class MirageBackend(_RoadmapBackend):
    name = "mirage"
    objective = "multimodal_alignment"
    modalities = ("text", "video", "fmri")
    populations = ("P_enc", "P_align", "P_bold")
    description = "MIRAGE: multimodal brain-aligned representation backend."


@register_backend
class NeuroformerBackend(_RoadmapBackend):
    name = "neuroformer"
    objective = "autoregressive_spiking"  # next-event prediction on neural data
    modalities = ("spikes", "video")
    populations = ("P_enc", "P_fus", "P_neural")
    description = "Neuroformer: multimodal autoregressive model of neural population activity."


@register_backend
class FmriLMBackend(_RoadmapBackend):
    name = "fmri_lm"
    objective = "autoregressive_dynamics"  # next-state prediction on brain states
    modalities = ("fmri",)
    populations = ("P_state", "P_bold")
    description = "fMRI-LM: autoregressive language-model-style model of cortical state dynamics."
