"""exp004 -- Mixed selectivity (linear vs non-linear conjunctions).

Quantifies the prevalence of non-linear mixed selectivity (Rigotti et al.
2013), the mechanistic origin of high shattering dimensionality. Sanity check
on synthetic data: a code built with interaction terms must show a higher
non-linear mixed-selectivity index than a purely additive code.
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp.mixed_selectivity import linear_vs_nonlinear_selectivity
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed


def _make_responses(n_factors, n_units, n_trials, interaction_strength, noise, seed):
    rng = np.random.default_rng(seed)
    factors = rng.integers(0, 2, size=(n_trials, n_factors)).astype(float)
    Fc = 2 * factors - 1
    w_main = rng.standard_normal((n_factors, n_units))
    resp = Fc @ w_main
    # add pairwise interactions
    for j in range(n_factors):
        for jj in range(j + 1, n_factors):
            w_int = rng.standard_normal(n_units) * interaction_strength
            resp += (Fc[:, j] * Fc[:, jj])[:, None] * w_int[None, :]
    resp += rng.standard_normal(resp.shape) * noise
    return resp, factors


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp004_mixed_selectivity")

    rows = []
    for strength, label in [(0.0, "additive"), (1.5, "nonlinear_mixed")]:
        resp, factors = _make_responses(
            n_factors=cfg.data.n_factors, n_units=128, n_trials=2000,
            interaction_strength=strength, noise=cfg.data.noise, seed=cfg.seed,
        )
        summary = linear_vs_nonlinear_selectivity(resp, factors)
        rows.append({"code": label, **summary})

    save_table(rows, out_dir / "mixed_selectivity.csv")
    save_json({"results": rows}, out_dir / "summary.json")
    print("[exp004] " + " | ".join(
        f"{r['code']}: NMSI={r['mean_nmsi']:.3f}" for r in rows) + f" -> {out_dir}")


if __name__ == "__main__":
    main()
