"""exp003 -- Geometry of abstraction (CCGP + shattering dimensionality).

The flagship analysis. Demonstrates the double dissociation that motivates the
research programme:

* a *factorised* code -> high CCGP (abstraction) at moderate shattering dim;
* a *non-linear mixed* code -> high shattering dim (expressivity) at chance CCGP.

On real data, this same routine is mapped per cortical parcel and regressed on
the principal cortical gradient (see docs/hypotheses and exp005/exp007).
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp.abstraction import abstraction_geometry
from tribe_interp.datasets import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
)
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed


def _first_factor_dichotomy(codes: np.ndarray) -> np.ndarray:
    """Dichotomy on the first factor (a 'meaningful' variable for CCGP)."""
    return codes[:, 0].astype(bool)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp003_ccgp")
    rng = np.random.default_rng(cfg.seed)

    rows = []
    for maker, label in [
        (make_factorized_representation, "factorized"),
        (make_nonlinear_mixed_representation, "nonlinear_mixed"),
    ]:
        X, conditions, codes = maker(
            n_factors=cfg.data.n_factors, n_features=cfg.data.n_features,
            n_trials_per_condition=cfg.data.n_trials_per_condition,
            noise=cfg.data.noise, seed=cfg.seed,
        )
        dich = _first_factor_dichotomy(codes)
        res = abstraction_geometry(
            X, conditions, dich,
            n_perm=cfg.stats.n_perm,
            classifier=cfg.stats.classifier,
            C=cfg.stats.svm_C,
            max_dichotomies=cfg.stats.max_dichotomies,
            seed=rng,
        )
        rows.append({
            "representation": label,
            "ccgp": res.ccgp,
            "ccgp_p": res.ccgp_p,
            "shattering_dim": res.shattering,
            "shattering_p": res.shattering_p,
            "fraction_separable": res.fraction_separable,
        })

    save_table(rows, out_dir / "abstraction_geometry.csv")
    save_json({"results": rows, "config": {"n_perm": cfg.stats.n_perm}}, out_dir / "summary.json")
    print("[exp003] " + " | ".join(
        f"{r['representation']}: CCGP={r['ccgp']:.2f}(p={r['ccgp_p']:.3f}) "
        f"SD={r['shattering_dim']:.2f}" for r in rows
    ) + f" -> {out_dir}")


if __name__ == "__main__":
    main()
