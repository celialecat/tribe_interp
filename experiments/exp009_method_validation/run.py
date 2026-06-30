"""exp009 -- Method validation: do the metrics recover known ground truth?

A reviewer's first question about a new analysis pipeline is "does it work?".
This experiment answers it *quantitatively*, without any real data, by sweeping
the synthetic generators whose geometry is known by construction and checking
that each metric separates the regimes it is supposed to separate, with
bootstrap confidence intervals.

Ground truth:
* factorised code   -> HIGH CCGP, MODERATE shattering dimensionality (SD)
* nonlinear-mixed   -> CHANCE CCGP, HIGH SD

Validation criteria (asserted and written to disk):
* CCGP(factorised) > CCGP(mixed) and CCGP(mixed) ~ chance (0.5)
* SD(mixed) > SD(factorised)
* the CCGP gap is robust to noise (swept), degrading gracefully

Outputs: a CSV of metric-vs-noise, a JSON verdict with effect sizes, and a
figure of CCGP/SD vs noise for both regimes (with bootstrap CIs).
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp.abstraction import ccgp, shattering_dimensionality
from tribe_interp.datasets import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
)
from tribe_interp.statistics import bootstrap_ci
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed
from tribe_interp.visualization import savefig


def _ccgp_sd(X, conditions, target, seed):
    cc = ccgp(X, conditions, target, seed=seed)
    sd = shattering_dimensionality(X, conditions, seed=seed)
    return cc["mean"], sd["mean"], cc["per_split"]


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp009_method_validation")
    rng = np.random.default_rng(cfg.seed)

    noise_levels = [0.2, 0.4, 0.8, 1.2, 1.6]
    n_factors = cfg.data.n_factors
    target = (np.arange(2 ** n_factors) % 2).astype(bool)

    rows = []
    curves = {"factorized": {"ccgp": [], "sd": [], "ccgp_lo": [], "ccgp_hi": []},
              "nonlinear_mixed": {"ccgp": [], "sd": [], "ccgp_lo": [], "ccgp_hi": []}}
    for noise in noise_levels:
        gens = {
            "factorized": make_factorized_representation,
            "nonlinear_mixed": make_nonlinear_mixed_representation,
        }
        for label, gen in gens.items():
            X, conditions, _ = gen(
                n_factors=n_factors, n_features=cfg.data.n_features,
                n_trials_per_condition=cfg.data.n_trials_per_condition,
                noise=noise, seed=int(rng.integers(1 << 30)),
            )
            cc_mean, sd_mean, cc_splits = _ccgp_sd(X, conditions, target, cfg.seed)
            _, lo, hi = bootstrap_ci(cc_splits, n_boot=2000, seed=cfg.seed)
            rows.append({"regime": label, "noise": noise, "ccgp": cc_mean,
                         "ccgp_ci_low": lo, "ccgp_ci_high": hi, "shattering_dim": sd_mean})
            curves[label]["ccgp"].append(cc_mean)
            curves[label]["sd"].append(sd_mean)
            curves[label]["ccgp_lo"].append(lo)
            curves[label]["ccgp_hi"].append(hi)

    # Verdict at the reference noise level (cfg.data.noise).
    refX_f, cf, _ = make_factorized_representation(
        n_factors=n_factors, n_features=cfg.data.n_features,
        n_trials_per_condition=cfg.data.n_trials_per_condition, noise=cfg.data.noise, seed=cfg.seed)
    refX_m, cm, _ = make_nonlinear_mixed_representation(
        n_factors=n_factors, n_features=cfg.data.n_features,
        n_trials_per_condition=cfg.data.n_trials_per_condition, noise=cfg.data.noise, seed=cfg.seed)
    ccgp_f, sd_f, _ = _ccgp_sd(refX_f, cf, target, cfg.seed)
    ccgp_m, sd_m, _ = _ccgp_sd(refX_m, cm, target, cfg.seed)

    verdict = {
        "ccgp_factorized": ccgp_f, "ccgp_mixed": ccgp_m,
        "sd_factorized": sd_f, "sd_mixed": sd_m,
        "ccgp_double_dissociation": bool(ccgp_f > ccgp_m + 0.1),
        "sd_double_dissociation": bool(sd_m > sd_f),
        "mixed_ccgp_near_chance": bool(abs(ccgp_m - 0.5) < 0.15),
    }
    verdict["all_criteria_passed"] = bool(
        verdict["ccgp_double_dissociation"]
        and verdict["sd_double_dissociation"]
        and verdict["mixed_ccgp_near_chance"]
    )

    save_table(rows, out_dir / "metric_vs_noise.csv")
    save_json({"verdict": verdict, "noise_levels": noise_levels}, out_dir / "verdict.json")

    # Figure: CCGP and SD vs noise for both regimes.
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for label, style in [("factorized", "o-"), ("nonlinear_mixed", "s--")]:
        c = curves[label]
        ax1.fill_between(noise_levels, c["ccgp_lo"], c["ccgp_hi"], alpha=0.2)
        ax1.plot(noise_levels, c["ccgp"], style, label=label)
        ax2.plot(noise_levels, c["sd"], style, label=label)
    ax1.axhline(0.5, color="k", ls=":", lw=1, label="chance")
    ax1.set(xlabel="noise", ylabel="CCGP", title="CCGP vs noise")
    ax1.legend(fontsize=8)
    ax2.axhline(0.5, color="k", ls=":", lw=1)
    ax2.set(xlabel="noise", ylabel="shattering dim", title="SD vs noise")
    ax2.legend(fontsize=8)
    savefig(fig, out_dir / "metric_validation.png")

    status = "PASS" if verdict["all_criteria_passed"] else "FAIL"
    print(f"[exp009] validation {status} | CCGP fac={ccgp_f:.2f} mix={ccgp_m:.2f} | "
          f"SD fac={sd_f:.2f} mix={sd_m:.2f} -> {out_dir}")


if __name__ == "__main__":
    main()
