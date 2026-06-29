"""exp002 -- Representational geometry across populations/layers.

Computes the dimensionality signatures (participation ratio, power-law exponent
of the eigenspectrum, TwoNN intrinsic dimension) that adjudicate between the
low-dimensional manifold view (Gallego) and the high-dimensional power-law view
(Stringer), and compares representational geometry across populations via CKA.

On synthetic data it contrasts a factorised vs a non-linear-mixed code as a
sanity check; on real data, point ``data=cneuromod`` and supply layerwise
activations.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from tribe_interp.datasets import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
)
from tribe_interp.geometry import (
    cka_linear,
    eigenspectrum,
    participation_ratio,
    powerlaw_exponent,
    twonn_intrinsic_dimension,
)
from tribe_interp.statistics import bootstrap_ci
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed
from tribe_interp.visualization import plot_eigenspectrum, savefig


def _describe(X, label, seed):
    eig = eigenspectrum(X)
    pr = participation_ratio(eigvals=eig)
    alpha, r2 = powerlaw_exponent(eig)
    idim = twonn_intrinsic_dimension(X, seed=seed)
    # bootstrap CI on participation ratio over samples
    point, lo, hi = bootstrap_ci(
        X, statistic=lambda d: participation_ratio(eigvals=eigenspectrum(d)),
        n_boot=300, seed=seed,
    )
    return {
        "label": label,
        "participation_ratio": pr,
        "pr_ci_low": lo,
        "pr_ci_high": hi,
        "powerlaw_alpha": alpha,
        "powerlaw_r2": r2,
        "intrinsic_dim_twonn": idim,
        "n_features": int(X.shape[1]),
    }, eig


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp002_geometry")

    Xf, _, _ = make_factorized_representation(
        n_factors=cfg.data.n_factors, n_features=cfg.data.n_features,
        n_trials_per_condition=cfg.data.n_trials_per_condition,
        noise=cfg.data.noise, seed=cfg.seed,
    )
    Xm, _, _ = make_nonlinear_mixed_representation(
        n_factors=cfg.data.n_factors, n_features=cfg.data.n_features,
        n_trials_per_condition=cfg.data.n_trials_per_condition,
        noise=cfg.data.noise, seed=cfg.seed,
    )

    rows = []
    for X, label in [(Xf, "factorized"), (Xm, "nonlinear_mixed")]:
        desc, eig = _describe(X, label, cfg.seed)
        rows.append(desc)
        fig = plot_eigenspectrum(eig, alpha=desc["powerlaw_alpha"], title=f"Eigenspectrum: {label}")
        savefig(fig, out_dir / f"eigenspectrum_{label}.png")

    cka = cka_linear(Xf, Xm)
    save_table(rows, out_dir / "geometry_descriptors.csv")
    save_json({"descriptors": rows, "cka_factorized_vs_mixed": cka}, out_dir / "summary.json")
    print(f"[exp002] PR(factorized)={rows[0]['participation_ratio']:.1f} "
          f"PR(mixed)={rows[1]['participation_ratio']:.1f} CKA={cka:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
