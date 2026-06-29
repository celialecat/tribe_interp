# Hypothèses falsifiables & correspondance code ↔ théorie

Question fondamentale (Dossier 3, Étape 4) :
> Le cortex optimise-t-il un compromis géométrique **expressivité ↔ abstraction**,
> organisé le long de la hiérarchie par la **prédiction multimodale naturaliste** ?

## Hypothèses maîtresses

| ID | Énoncé | Population | Métrique (module) | Réfutation | Statut a priori |
|----|--------|------------|-------------------|------------|-----------------|
| H1 | P_fus a une géométrie **émergente** (≠ P_enc) | P_enc vs P_fus | CCGP/SD/α/PR (`abstraction`, `geometry`) | CCGP/SD(P_fus)≈P_enc | SUGGÉRÉ |
| H2 | **Gradient d'abstraction** : CCGP ↗ vers le transmodal, profil distinct de SD | P_fus (couches), P_bold (gradient) | CCGP, SD par parcelle | pas de monotonie / colinéaire | SPÉCULATIF |
| H3 | Le compromis dépend de l'**objectif multimodal** | P_fus (variantes ré-entraînées) | CCGP/SD, synergy (`multimodal`) | invariance à l'objectif | SPÉCULATIF |
| H4 | **Double dissociation** causale abstraction/expressivité | P_fus | ΔCCGP vs ΔSD (`causal`) | ablations interchangeables | SPÉCULATIF |
| H5 | La carte CCGP/SD se retrouve en **ECoG/7T** | (biologique) | CCGP/SD neuronaux | pas de gradient biologique | SPÉCULATIF |

## Garde-fous (E1–E3)
- **E1** : ne jamais confondre P_enc / P_fus / P_bold. Toute analyse rapporte la population.
- **E2** : circularité — privilégier émergence (P_fus−P_enc), OOD, métriques non-refit (CCGP/SD), théorie a priori.
- **E3** : cortex ≠ transformeur — étiqueter DÉMONTRÉ / SUGGÉRÉ / SPÉCULATIF.

## Correspondance expériences ↔ hypothèses
- `exp001_baseline` → validation pipeline + carte d'encodage (préalable à tout).
- `exp002_geometry` → H1 (dimension, α, PR ; double dissociation factorisé/mixte en sanity-check).
- `exp003_ccgp` → H1/H2 (CCGP & SD, double dissociation).
- `exp004_mixed_selectivity` → mécanisme d'expressivité (NMSI).
- `exp005_multimodal` → H3 / volet bayésien (synergy, fiabilité).
- `exp006_predictive_coding` → volet predictive/successor (horizon temporel).
- `exp007_ablation` → H4 (causalité représentationnelle).
