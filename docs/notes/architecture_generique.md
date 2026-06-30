# Architecture générique multi-backend

> `tribe_interp` n'est **pas** spécifique à TRIBE. TRIBE est le **premier backend** d'une plateforme conçue pour accueillir d'autres modèles d'encodage cérébral (BrainLM, MindEye, MIRAGE, Neuroformer, fMRI-LM…) et, plus largement, pour tester des théories computationnelles du cortex (cf. Dossier 3, Partie VI).

## Principe

Tout modèle d'encodage cérébral est encapsulé dans un **`BrainEncoderBackend`** (interface abstraite, `src/tribe_interp/backends/base.py`) qui expose ses représentations sous une forme standard : un **`RepresentationBundle`** portant des **populations nommées** (pour TRIBE : `P_enc` / `P_fus` / `P_bold` — garde-fou E1). La boîte à outils scientifique (`geometry`, `abstraction`, `multimodal`, `mixed_selectivity`, `manifolds`, `causal`, `statistics`) opère **uniformément sur ces tableaux**, indépendamment du modèle qui les a produits.

```
stimuli/features ──► BrainEncoderBackend.extract() ──► RepresentationBundle
                                                          ├─ populations: {name -> (n, d)}
                                                          ├─ conditions: (n,)
                                                          ├─ layers (optionnel)
                                                          └─ meta: {objective, ...}
                                                                  │
                              boîte à outils scientifique (NumPy) ─┘
                              CCGP / SD / PR / α / RSA / CKA / PID / ablation
```

## Composants

| Fichier | Rôle |
|---------|------|
| `backends/base.py` | `RepresentationBundle` (dataclass) + `BrainEncoderBackend` (ABC). Pur NumPy, pas de torch. |
| `backends/registry.py` | `register_backend` (décorateur), `get_backend(name)`, `list_backends()`, `available_backends()`. |
| `backends/tribe.py` | **Backend de référence** TRIBE. Chemin synthétique (CPU, sans torch) + chemin modèle (torch, optionnel). |
| `backends/stubs.py` | Backends **roadmap** (BrainLM, MindEye, MIRAGE, Neuroformer, fMRI-LM) : métadonnées + `objective`, `extract` lève `NotImplementedError`. |
| `configs/backend/*.yaml` | Sélection du backend par Hydra (`backend=tribe`). |

## Attribut clé : `objective`

Chaque backend déclare l'**objectif normatif** sous lequel il est entraîné (`multimodal_predictive`, `masked_reconstruction`, `generative_reconstruction`, `autoregressive_dynamics`…). C'est le substrat du **programme de neurosciences normatives inverses** (Dossier 3, VI.6) : balayer une famille de backends couvrant l'espace des objectifs, mesurer leur géométrie avec les **mêmes** métriques, puis tester si la géométrie corticale **identifie** l'objectif. Un modèle unique ne peut pas trancher ; la généricité est donc une **exigence scientifique**, pas seulement logicielle.

## Ajouter un backend

1. Sous-classer `BrainEncoderBackend`, définir `name`, `objective`, `modalities`, `populations`.
2. Implémenter `extract(...) -> RepresentationBundle` (remplir les populations nommées ; garder E1 : ne jamais fusionner P_enc/P_fus/P_bold).
3. Décorer avec `@register_backend`, ajouter `configs/backend/<name>.yaml`.
4. Toutes les expériences existantes (`exp001`–`exp008`) tournent alors sur ce backend sans modification.

## Démonstration

`experiments/exp008_backend_compare/run.py` sélectionne un backend par son nom, extrait un `RepresentationBundle`, et calcule CCGP/SD/PR/α **par population** — sans aucune référence aux spécificités de TRIBE. Changer `backend.name` suffit à analyser un autre modèle sous le pipeline identique.
