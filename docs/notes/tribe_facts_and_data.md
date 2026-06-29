# Notes — TRIBE v2, données, et intégration réelle

## TRIBE v2 (Meta) — faits vérifiés (arXiv:2507.22229)
- **Tâche** : encodeur cérébral trimodal, état de l'art Algonauts 2025.
- **Encodeurs gelés** : texte = Llama-3.2-3B ; audio = Wav2Vec-BERT-2.0 ; vidéo = V-JEPA 2 (giant).
- **Tête de fusion** : transformeur **8 couches**, **d=1024**, peu profonde (≈ 3 jetons modalité / pas de temps). **Seule partie apprise.**
- **Sortie** : **1 000 parcelles Schaefer** (MNI152NLin2009cAsym), readout linéaire conditionné par sujet.
- **Entraînement** : modality dropout ; CNeuroMod.

## Données (CNeuroMod / Algonauts 2025)
- 4 sujets, >80 h fMRI/sujet ; films naturalistes.
- Parcellation Schaefer-1000.
- Films OOD pour validation hors-distribution (Pulp Fiction, Princess Mononoke, Passe-partout, World of Tomorrow, Planet Earth, Charlie Chaplin…).

## Trois populations (E1)
| Pop | Quoi | Apprise ? | Intérêt |
|-----|------|-----------|---------|
| P_enc | activations encodeurs gelés | non | héritage modèles de fondation |
| **P_fus** | flux résiduel fusion (8×1024) | **oui** | **objet d'étude** |
| P_bold | 1000 parcelles prédites | readout linéaire | image linéaire de P_fus |

## Brancher les données réelles (TODO d'intégration)
1. Extraire P_enc : passer les stimuli dans les 3 encodeurs gelés, mettre en cache (`datasets/` → registre d'extraction).
2. Aligner sur la grille TR du BOLD (HRF / déconvolution si besoin).
3. Charger le BOLD Schaefer-1000 par sujet (`configs/data/cneuromod.yaml`).
4. Entraîner `tribe_full` (GPU) via `tribe/train.py`.
5. Mettre en cache P_fus (hooks `TribeEncoder.enable_activation_cache`) et P_bold.
6. Définir les **conditions** (segments annotés) pour CCGP/SD.

Tant que les données ne sont pas branchées, tout tourne sur `datasets/synthetic.py`
(géométrie connue) — suffisant pour valider la chaîne d'analyse.

## Historique des dossiers
- **Dossier 1** (`/home/ubuntu/dossier_TRIBE_interpretabilite.md`) — évaluation des 6 pistes d'interprétabilité.
- **Dossier 2** (`/home/ubuntu/dossier2_TRIBE_geometrie_corticale.md`) — neuro d'abord, 12 hypothèses, question phare = géométrie de l'abstraction.
- **Dossier 3** (`docs/revue_bibliographique/`) — 15 théories, comparaison, question fondamentale, programme.
