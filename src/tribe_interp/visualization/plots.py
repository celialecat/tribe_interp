"""Publication-oriented plotting helpers (matplotlib, headless-safe)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def savefig(fig, path: str | Path, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_eigenspectrum(eigvals, alpha=None, title="Eigenspectrum"):
    eigvals = np.asarray(eigvals)
    ranks = np.arange(1, len(eigvals) + 1)
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.loglog(ranks, eigvals / eigvals[0], ".", ms=3)
    if alpha is not None:
        ax.loglog(ranks, ranks.astype(float) ** (-alpha), "r-", lw=1,
                  label=f"power law $\\alpha$={alpha:.2f}")
        ax.legend(fontsize=8)
    ax.set_xlabel("rank")
    ax.set_ylabel("normalised variance")
    ax.set_title(title, fontsize=10)
    return fig


def plot_layerwise(values, labels=None, ylabel="metric", title=""):
    values = np.asarray(values)
    x = np.arange(len(values))
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.plot(x, values, "o-")
    ax.set_xticks(x)
    if labels is not None:
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("layer / population")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    return fig


def plot_ccgp_sd_vs_gradient(gradient, ccgp, sd, title="Abstraction geometry vs gradient"):
    """Scatter of CCGP and shattering dimensionality against a cortical gradient."""
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.scatter(gradient, ccgp, s=10, alpha=0.6, label="CCGP")
    ax.scatter(gradient, sd, s=10, alpha=0.6, label="shattering dim", marker="^")
    ax.set_xlabel("cortical gradient (unimodal -> transmodal)")
    ax.set_ylabel("decoding accuracy")
    ax.axhline(0.5, color="k", lw=0.5, ls="--")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    return fig
