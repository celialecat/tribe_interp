"""exp007 -- Causal ablation of high-mixed-selectivity directions.

Tests whether the dimensions carrying non-linear mixed selectivity are causally
necessary for a (linear) readout, vs matched random dimensions. This is the
representation-level analogue of the lesion / inactivation experiments proposed
for biological validation (see docs/hypotheses).
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.linear_model import Ridge

from tribe_interp.causal import ablation_effect
from tribe_interp.mixed_selectivity import nonlinear_mixed_selectivity_index
from tribe_interp.statistics import paired_permutation_pvalue
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed


def _r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp007_ablation")
    rng = np.random.default_rng(cfg.seed)

    # build a representation with mixed selectivity and a target that depends on it
    n, n_units, n_factors = 2000, 128, cfg.data.n_factors
    factors = rng.integers(0, 2, size=(n, n_factors)).astype(float)
    Fc = 2 * factors - 1
    w_main = rng.standard_normal((n_factors, n_units))
    R = Fc @ w_main
    int_term = (Fc[:, 0] * Fc[:, 1])[:, None] * (rng.standard_normal(n_units) * 1.5)[None, :]
    R = R + int_term + rng.standard_normal((n, n_units)) * cfg.data.noise
    # target depends on the interaction (so mixed-selectivity dims should matter)
    y = (Fc[:, 0] * Fc[:, 1]) + 0.5 * Fc[:, 0] + rng.standard_normal(n) * 0.3

    readout = Ridge(alpha=1.0).fit(R, y)
    nmsi = nonlinear_mixed_selectivity_index(R, factors)
    k = max(5, n_units // 10)
    top_dims = np.argsort(nmsi)[::-1][:k]

    deltas_top, deltas_rand = [], []
    for rep in range(20):
        rand_dims = rng.choice(n_units, size=k, replace=False)
        eff_top = ablation_effect(R, readout, y, top_dims, _r2, mode="resample", seed=rep)
        eff_rand = ablation_effect(R, readout, y, rand_dims, _r2, mode="resample", seed=rep)
        deltas_top.append(eff_top["delta"])
        deltas_rand.append(eff_rand["delta"])

    obs, p = paired_permutation_pvalue(np.array(deltas_top), np.array(deltas_rand))
    rows = [{"ablation": "top_mixed_selectivity", "mean_delta_r2": float(np.mean(deltas_top))},
            {"ablation": "random_dims", "mean_delta_r2": float(np.mean(deltas_rand))}]
    save_table(rows, out_dir / "ablation_effects.csv")
    save_json({"results": rows, "paired_diff": obs, "p_value": p}, out_dir / "summary.json")
    print(f"[exp007] delta(top)={np.mean(deltas_top):.3f} delta(rand)={np.mean(deltas_rand):.3f} "
          f"p={p:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
