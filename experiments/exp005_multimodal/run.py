"""exp005 -- Multimodal integration: shared subspace vs synergy.

Tests whether two modalities are combined redundantly, additively, or
synergistically (super-additive non-linear residual), and whether they share an
aligned subspace (CCA). The synthetic generator builds a target that depends on
a non-linear product of the two modalities, which must yield a positive synergy
index and a non-zero shared subspace.
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp.multimodal import additivity_residual, shared_subspace_cca
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp005_multimodal")
    rng = np.random.default_rng(cfg.seed)

    n, da, db, k = 1500, 20, 20, 5
    shared = rng.standard_normal((n, k))
    Wa = rng.standard_normal((k, da))
    Wb = rng.standard_normal((k, db))
    Xa = shared @ Wa + rng.standard_normal((n, da)) * 0.5
    Xb = shared @ Wb + rng.standard_normal((n, db)) * 0.5

    rows = []
    for synergy_strength, label in [(0.0, "additive_target"), (2.0, "synergistic_target")]:
        y = Xa[:, 0] + Xb[:, 0] + synergy_strength * (Xa[:, 1] * Xb[:, 1])
        y += rng.standard_normal(n) * 0.3
        add = additivity_residual(Xa, Xb, y, n_splits=5, seed=cfg.seed)
        cca = shared_subspace_cca(Xa, Xb, n_components=k)
        rows.append({
            "target": label,
            **{f"add_{kk}": vv for kk, vv in add.items()},
            "shared_subspace_mean_cca": cca["mean"],
        })

    save_table(rows, out_dir / "multimodal_integration.csv")
    save_json({"results": rows}, out_dir / "summary.json")
    print("[exp005] " + " | ".join(
        f"{r['target']}: synergy={r['add_nonadditive_residual']:.3f} "
        f"CCA={r['shared_subspace_mean_cca']:.2f}" for r in rows) + f" -> {out_dir}")


if __name__ == "__main__":
    main()
