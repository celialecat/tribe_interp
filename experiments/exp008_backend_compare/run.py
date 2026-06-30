"""exp008 -- Generic backend sweep (platform demo + inverse-normative skeleton).

This experiment never mentions TRIBE specifics. It selects a backend by name
through the generic registry, extracts a ``RepresentationBundle``, and computes
the same geometry/abstraction signatures *per population* (e.g. P_enc vs P_fus
vs P_bold). This demonstrates two things:

* the platform is **model-agnostic** -- swap ``backend.name`` to analyse any
  registered brain-encoder under the identical pipeline;
* the **inverse-normative** skeleton (Dossier 3, VI.6): each backend carries an
  ``objective``; sweeping backends and tabulating geometry-vs-objective is the
  substrate for asking which objective the cortical geometry identifies.

Run:
    python experiments/exp008_backend_compare/run.py backend=tribe backend.regime=factorized
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp import get_backend, list_backends
from tribe_interp.abstraction import ccgp, shattering_dimensionality
from tribe_interp.geometry import eigenspectrum, participation_ratio, powerlaw_exponent
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed


def _population_signatures(X, conditions, target_dichotomy, seed):
    eig = eigenspectrum(X)
    alpha, _ = powerlaw_exponent(eig)
    return {
        "participation_ratio": participation_ratio(eigvals=eig),
        "powerlaw_alpha": alpha,
        "ccgp": ccgp(X, conditions, target_dichotomy, seed=seed)["mean"],
        "shattering_dim": shattering_dimensionality(X, conditions, seed=seed)["mean"],
        "n_features": int(X.shape[1]),
    }


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp008_backend_compare")

    backend = get_backend(cfg.backend.name)
    bundle = backend.extract(
        regime=cfg.backend.get("regime", "factorized"),
        n_factors=cfg.data.n_factors,
        n_features=cfg.data.n_features,
        n_trials_per_condition=cfg.data.n_trials_per_condition,
        noise=cfg.data.noise,
        n_parcels=cfg.backend.get("n_parcels", 200),
        seed=cfg.seed,
    )

    # First binary factor as the target dichotomy across the condition codes.
    n_conditions = int(bundle.conditions.max()) + 1
    target = (np.arange(n_conditions) % 2).astype(bool)

    rows = []
    for pop in bundle.names():
        sig = _population_signatures(bundle[pop], bundle.conditions, target, cfg.seed)
        sig.update({"backend": backend.name, "objective": backend.objective, "population": pop})
        rows.append(sig)

    save_table(rows, out_dir / "backend_population_signatures.csv")
    save_json(
        {
            "selected_backend": backend.describe(),
            "registered_backends": list_backends(),
            "signatures": rows,
        },
        out_dir / "summary.json",
    )
    fus = next(r for r in rows if r["population"] == "P_fus")
    enc = next(r for r in rows if r["population"] == "P_enc")
    print(
        f"[exp008] backend={backend.name} objective={backend.objective} | "
        f"P_enc CCGP={enc['ccgp']:.2f} SD={enc['shattering_dim']:.2f} | "
        f"P_fus CCGP={fus['ccgp']:.2f} SD={fus['shattering_dim']:.2f} -> {out_dir}"
    )


if __name__ == "__main__":
    main()
