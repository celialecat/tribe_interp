# tribe_interp

**A virtual-laboratory platform for testing computational theories of the human cortex.**

This is **not** a model-interpretability project about TRIBE. It is a
**computational-neuroscience** research platform that asks: *which computational
principles are necessary and sufficient to reproduce the functional organization
of the human cortex?* [TRIBE v2 (Meta)](https://arxiv.org/abs/2507.22229) — a
state-of-the-art trimodal brain encoder — is used as a **perturbable virtual
laboratory** to test those principles.

> **Central question.** *Does the cortex optimize a geometric trade-off between
> expressivity (high-dimensional / mixed selectivity) and abstraction
> (generalization / factorization), organized along the cortical hierarchy by
> the demands of naturalistic multimodal prediction?*

See [`docs/revue_bibliographique/dossier3_theories_computationnelles_cortex.md`](docs/revue_bibliographique/dossier3_theories_computationnelles_cortex.md)
for the full scientific dossier (15 theories, comparative tables, testability,
the central question, and the 5-study research program + roadmap).

---

## The three representation populations (epistemic guard E1)

TRIBE has frozen foundation encoders and a small trained fusion head. We never
conflate:

| Population | What | Learned? | Role |
|-----------|------|----------|------|
| `P_enc` | frozen encoder activations (Llama-3.2-3B, Wav2Vec-BERT-2.0, V-JEPA 2) | no | inherited from foundation models |
| **`P_fus`** | residual stream of the 8-layer fusion transformer | **yes** | **object of study** |
| `P_bold` | 1000 predicted Schaefer parcels | linear readout | linear image of `P_fus` |

Two further guards drive every design choice: **E2** (TRIBE refits BOLD →
value only from *emergent* properties, OOD, and a-priori theory) and **E3**
(cortex ≠ transformer → claims are labelled DEMONSTRATED / SUGGESTED /
SPECULATIVE). Details in the dossier.

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core scientific toolbox + tests
# optional extras:
pip install -e ".[torch]"        # TRIBE head training / activation hooks
pip install -e ".[features,interp,viz]"
```

The **core toolbox** (geometry, abstraction, mixed selectivity, multimodal,
manifolds, statistics) is pure NumPy/SciPy/scikit-learn — no GPU, no large
models — so the whole analysis pipeline runs and is unit-tested on a laptop.

## Quickstart

```bash
# run the full suite of experiments on synthetic data (CPU, reproducible)
bash scripts/run_all.sh

# a single experiment, with Hydra overrides
python experiments/exp003_ccgp/run.py data.n_factors=4 stats.n_perm=500

# tests
pytest -q
```

Every experiment writes figures, tables (CSV) and statistics (JSON) under
`results/<exp_name>/`.

---

## Repository layout

```
tribe_interp/
  docs/
    revue_bibliographique/   # dossiers 1-3 (literature + theories + program)
    hypotheses/              # falsifiable hypotheses H1-H5 <-> code map
    notes/                   # TRIBE facts, data integration plan
  papers/                    # article outline + figures
  configs/                   # Hydra configs (data / model / stats / experiment)
  src/tribe_interp/
    backends/                # GENERIC brain-encoder interface (TRIBE + roadmap stubs)
    datasets/                # synthetic data with KNOWN geometry + CNeuroMod hooks
    models/                  # faithful TRIBE head (torch, optional)
    tribe/                   # training loop, glue
    geometry/                # eigenspectrum, PR, power-law, RSA, CKA, subspaces, TwoNN
    abstraction/             # CCGP + shattering dimensionality (Bernardi 2020)
    mixed_selectivity/       # ANOVA / non-linear mixed-selectivity index
    multimodal/              # additivity / synergy / shared-subspace CCA
    manifolds/               # Procrustes manifold alignment
    causal/                  # representation-level ablation (zero/mean/resample)
    interpretability/        # linear probes
    statistics/              # block-permutation, FDR, bootstrap, noise ceiling, effect sizes
    visualization/           # publication plots
  experiments/               # exp001..exp009, each independent & Hydra-driven
  tests/                     # pytest (toolbox validated on ground-truth synthetic data)
  scripts/                   # run_all.sh
  results/                   # auto-generated outputs (gitignored)
```

## Implemented now

- **Scientific toolbox** (fully unit-tested, 37 tests, ruff-clean, CI on 3.10/3.12): dimensionality
  (`participation_ratio`, `powerlaw_exponent`, `twonn_intrinsic_dimension`),
  similarity (`rsa`, `cka_linear`), subspaces (`principal_angles`),
  **abstraction** (`ccgp`, `shattering_dimensionality`, `abstraction_geometry`),
  **mixed selectivity** (`nonlinear_mixed_selectivity_index`), **multimodal**
  (`additivity_residual`, `redundancy_synergy_index`, `shared_subspace_cca`),
  **manifolds** (`manifold_alignment`), **causal** (`ablate_dimensions`,
  `ablation_effect`), **statistics** (`block_permutation_pvalue`, `fdr_bh`,
  `bootstrap_ci`, `noise_ceiling_repeats`/`_splithalf` + `normalize_by_ceiling`,
  `cohens_d_paired`). Linear decoders standardise features inside CV folds
  (no leakage), as required for high-dimensional activations.
- **Faithful TRIBE head** (`models/tribe_model.py`): 3 frozen-feature
  projections + modality tokens + temporal transformer + subject-conditioned
  readout, with activation-cache hooks for `P_fus`, modality dropout, and a
  reference training loop.
- **Synthetic data with known geometry** (`datasets/synthetic.py`): factorized
  (high CCGP) vs non-linear-mixed (high SD) generators → ground truth for tests.
- **9 runnable experiments** (`exp001`..`exp009`) producing figures/tables/stats.
  `exp009_method_validation` *quantitatively proves* the metrics recover known
  ground-truth geometry (CCGP/SD double dissociation) with bootstrap CIs — the
  "does the pipeline work?" check a reviewer asks for first.

## Not TRIBE-specific: a multi-backend platform

Every brain-encoding model is wrapped as a `BrainEncoderBackend` exposing its
representations as a standard `RepresentationBundle` (named populations, e.g.
`P_enc`/`P_fus`/`P_bold`), so the scientific toolbox runs uniformly across models.
TRIBE is the **first** backend; BrainLM / MindEye / MIRAGE / Neuroformer / fMRI-LM
are registered as roadmap stubs spanning **different normative objectives** — the
substrate for the inverse-normative programme (Dossier 3, Partie VI.6). Swap models
with a single Hydra override:

```bash
python experiments/exp008_backend_compare/run.py backend=tribe backend.regime=mixed
```

See `docs/notes/architecture_generique.md` and `src/tribe_interp/backends/`.

## Next (data integration)

Branch real CNeuroMod features/BOLD (`configs/data/cneuromod.yaml`), extract
`P_enc`, train `tribe_full`, cache `P_fus`/`P_bold`, then run the same analyses.
See `docs/notes/tribe_facts_and_data.md`.

## Key references

Bernardi et al. 2020 (Cell); Stringer et al. 2019 (Nature); Rigotti et al. 2013
(Nature); Margulies et al. 2016 (PNAS); Semedo et al. 2019 (Neuron); Gallego et
al. 2018/2020 (Nat. Neurosci.); Kriegeskorte 2008; Kornblith et al. 2019;
d'Ascoli et al. 2025 (TRIBE, arXiv:2507.22229).
