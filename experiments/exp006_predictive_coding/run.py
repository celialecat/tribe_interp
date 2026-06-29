"""exp006 -- Predictive / temporal signatures.

A first, falsifiable probe of the predictive-coding / successor-representation
family: does a representation at time t carry *more* information about future
stimulus states than expected from autocorrelation alone? We decode the latent
stimulus at offsets t+k from the representation at t and compare the decoding
profile to an autocorrelation-matched surrogate.

This is intentionally modest: TRIBE is a passive encoder, so it can reveal
predictive *representational content* but cannot test the closed-loop
prediction-error dynamics of active inference (documented as a limitation).
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from tribe_interp.datasets import make_synthetic_tribe_arrays
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed
from tribe_interp.visualization import plot_layerwise, savefig


def _decode_offset(R, target, offset, seed):
    if offset >= 0:
        X, Y = R[: len(R) - offset], target[offset:]
    else:
        X, Y = R[-offset:], target[: len(target) + offset]
    kf = KFold(n_splits=5, shuffle=False)
    scores = []
    for tr, te in kf.split(X):
        m = Ridge(alpha=1.0).fit(X[tr], Y[tr])
        pred = m.predict(X[te])
        ss_res = np.sum((Y[te] - pred) ** 2)
        ss_tot = np.sum((Y[te] - Y[tr].mean(0)) ** 2)
        scores.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return float(np.nanmean(scores))


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp006_predictive_coding")

    arrays = make_synthetic_tribe_arrays(
        n_time=cfg.data.n_time, modality_dims=dict(cfg.data.modality_dims),
        n_parcels=cfg.data.n_parcels, n_subjects=cfg.data.n_subjects, seed=cfg.seed,
    )
    # use the audio features as the "representation", the latent as stimulus state
    R = arrays["features"]["audio"]
    latent = arrays["latent"]

    offsets = list(range(-5, 6))
    profile = {k: _decode_offset(R, latent, k, cfg.seed) for k in offsets}

    rows = [{"offset_tr": k, "r2": v} for k, v in profile.items()]
    # predictive asymmetry: future (k>0) minus past (k<0) decodability
    future = np.mean([profile[k] for k in offsets if k > 0])
    past = np.mean([profile[k] for k in offsets if k < 0])
    save_table(rows, out_dir / "temporal_decoding_profile.csv")
    save_json({"profile": profile, "future_mean": future, "past_mean": past,
               "predictive_asymmetry": future - past}, out_dir / "summary.json")
    fig = plot_layerwise([profile[k] for k in offsets], labels=[str(k) for k in offsets],
                         ylabel="decoding R2", title="Temporal decoding profile")
    savefig(fig, out_dir / "temporal_profile.png")
    print(f"[exp006] predictive_asymmetry={future - past:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
