"""exp001 -- Baseline: fit a TRIBE encoder and report parcelwise encoding score.

Establishes that the (synthetic or real) pipeline runs end-to-end and produces
the encoding-performance map that every downstream analysis is conditioned on
(noise-ceiling normalisation hooks included). Runs the PyTorch TRIBE head if
torch is installed, otherwise a ridge-regression encoding baseline so the
experiment is always reproducible.
"""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig

from tribe_interp.datasets import make_synthetic_tribe_arrays
from tribe_interp.utils import get_results_dir, save_json, save_table, set_seed
from tribe_interp.visualization import plot_layerwise, savefig


def _ridge_baseline(cfg, arrays):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split

    feats = np.hstack([arrays["features"][m] for m in arrays["features"]])
    scores = []
    for s, bold in arrays["bold"].items():
        Xtr, Xte, ytr, yte = train_test_split(feats, bold, test_size=0.3, random_state=cfg.seed)
        model = Ridge(alpha=1.0).fit(Xtr, ytr)
        pred = model.predict(Xte)
        r = _parcelwise_r(pred, yte)
        scores.append(r)
    return np.mean(scores, axis=0)


def _parcelwise_r(pred, target):
    p = pred - pred.mean(0, keepdims=True)
    t = target - target.mean(0, keepdims=True)
    num = (p * t).sum(0)
    den = np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0))
    return np.where(den > 0, num / den, 0.0)


def _torch_baseline(cfg, out_dir):
    import torch  # noqa: F401

    from tribe_interp.datasets import SyntheticTribeDataset
    from tribe_interp.models import TribeConfig, TribeEncoder
    from tribe_interp.tribe import TrainConfig, train_tribe
    from tribe_interp.tribe.train import parcelwise_pearson

    ds = SyntheticTribeDataset(
        n_time=cfg.data.n_time,
        window=cfg.model.max_time if cfg.model.max_time <= cfg.data.window else cfg.data.window,
        modality_dims=dict(cfg.data.modality_dims),
        n_parcels=cfg.data.n_parcels,
        n_subjects=cfg.data.n_subjects,
        seed=cfg.seed,
    )
    mcfg = TribeConfig(
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        d_ff=cfg.model.d_ff,
        dropout=cfg.model.dropout,
        n_parcels=cfg.data.n_parcels,
        n_subjects=cfg.data.n_subjects,
        modality_dims=dict(cfg.data.modality_dims),
        modality_dropout=cfg.model.modality_dropout,
        max_time=cfg.data.window,
    )
    model = TribeEncoder(mcfg)
    model, history = train_tribe(model, ds, TrainConfig(epochs=3, batch_size=4, seed=cfg.seed))
    save_json(history, out_dir / "train_history.json")

    # evaluate on the dataset
    import torch as T
    from torch.utils.data import DataLoader

    from tribe_interp.tribe.train import _collate

    model.eval()
    preds, targs = [], []
    with T.no_grad():
        for batch in DataLoader(ds, batch_size=4, collate_fn=_collate):
            pred = model(batch["features"], batch["subject_id"])
            preds.append(pred.numpy())
            targs.append(batch["bold"].numpy())
    pred = np.concatenate(preds)
    targ = np.concatenate(targs)
    return parcelwise_pearson(pred, targ)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    out_dir = get_results_dir("exp001_baseline")

    arrays = make_synthetic_tribe_arrays(
        n_time=cfg.data.n_time,
        modality_dims=dict(cfg.data.modality_dims),
        n_parcels=cfg.data.n_parcels,
        n_subjects=cfg.data.n_subjects,
        seed=cfg.seed,
    )
    try:
        scores = _torch_baseline(cfg, out_dir)
        backend = "torch_tribe_head"
    except ImportError:
        scores = _ridge_baseline(cfg, arrays)
        backend = "ridge_encoding_baseline"

    summary = {
        "backend": backend,
        "mean_pearson": float(np.mean(scores)),
        "median_pearson": float(np.median(scores)),
        "frac_parcels_r_gt_0.1": float(np.mean(scores > 0.1)),
        "n_parcels": int(scores.shape[0]),
    }
    save_json(summary, out_dir / "summary.json")
    save_table([{"parcel": i, "pearson_r": float(r)} for i, r in enumerate(scores)],
               out_dir / "parcelwise_scores.csv")
    fig = plot_layerwise(np.sort(scores)[::-1][:50], ylabel="Pearson r",
                         title=f"Top-50 parcel encoding scores ({backend})")
    savefig(fig, out_dir / "top_parcels.png")
    print(f"[exp001] backend={backend} mean r={summary['mean_pearson']:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
