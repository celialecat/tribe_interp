# Références ancres (vérifiées)

> Ce fichier liste les références **fondatrices vérifiées** sur lesquelles reposent
> les méthodes du dépôt et les affirmations centrales des dossiers. Avant toute
> soumission, **chaque** citation des dossiers 1–3 doit être recoupée avec une
> entrée vérifiée (DOI/arXiv) ; les références neuro classiques citées de mémoire
> dans les dossiers (Hasson, Haxby, etc.) sont à re-sourcer en BibTeX. Statut :
> ✅ vérifiée (DOI/arXiv connu) · ⚠️ à confirmer avant soumission.

## Géométrie / abstraction / dimensionnalité (méthodes implémentées)

- ✅ **Bernardi et al. 2020**, *The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex*, Cell 183(4):954–967. DOI:10.1016/j.cell.2020.09.031. — CCGP + shattering dimensionality (`abstraction/`).
- ✅ **Rigotti et al. 2013**, *The importance of mixed selectivity in complex cognitive tasks*, Nature 497:585–590. DOI:10.1038/nature12160. — mixed selectivity, dimensionnalité (`mixed_selectivity/`).
- ✅ **Stringer et al. 2019**, *High-dimensional geometry of population responses in visual cortex*, Nature 571:361–365. DOI:10.1038/s41586-019-1346-5. — exposant en loi de puissance (`geometry/dimensionality.py`).
- ✅ **Gallego et al. 2017**, *Neural Manifolds for the Control of Movement*, Neuron 94(5):978–984. DOI:10.1016/j.neuron.2017.05.025. — manifolds neuronaux.
- ✅ **Gallego et al. 2020**, *Long-term stability of cortical population dynamics*, Nat. Neurosci. 23:260–270. DOI:10.1038/s41593-019-0555-4. — alignement de manifolds (`manifolds/`).
- ✅ **Facco et al. 2017**, *Estimating the intrinsic dimension of datasets…(TwoNN)*, Sci. Rep. 7:12140. DOI:10.1038/s41598-017-11873-y. — `twonn_intrinsic_dimension`.
- ✅ **Kriegeskorte et al. 2008**, *Representational similarity analysis*, Front. Syst. Neurosci. 2:4. DOI:10.3389/neuro.06.004.2008. — RSA (`geometry/`).
- ✅ **Kornblith et al. 2019**, *Similarity of Neural Network Representations Revisited (CKA)*, ICML. arXiv:1905.00414. — CKA (`geometry/`).

## Communication / hiérarchie / gradients

- ✅ **Semedo et al. 2019**, *Cortical Areas Interact through a Communication Subspace*, Neuron 102(1):249–259. DOI:10.1016/j.neuron.2019.01.026. — sous-espaces de communication.
- ✅ **Margulies et al. 2016**, *Situating the default-mode network along a principal gradient…*, PNAS 113(44):12574–12579. DOI:10.1073/pnas.1608282113. — gradient cortical principal.
- ⚠️ **Hasson / Honey / Nastase** (fenêtres temporelles, traitement hiérarchique naturaliste) — re-sourcer les DOIs exacts.

## Théories normatives

- ✅ **Rao & Ballard 1999**, *Predictive coding in the visual cortex*, Nat. Neurosci. 2:79–87. DOI:10.1038/4580.
- ✅ **Friston 2010**, *The free-energy principle: a unified brain theory?*, Nat. Rev. Neurosci. 11:127–138. DOI:10.1038/nrn2787. — active inference / free energy.
- ✅ **Barlow 1961**, *Possible principles underlying the transformation of sensory messages* — efficient coding. (chapitre, à citer en BibTeX `incollection`).
- ⚠️ **Dayan 1993 / Stachenfeld et al. 2017** (successor representations) — re-sourcer.
- ⚠️ **Dehaene & Changeux** (global workspace / ignition) — re-sourcer.

## Statistiques

- ✅ **Benjamini & Hochberg 1995**, *Controlling the false discovery rate*, JRSS-B 57(1):289–300. — `fdr_bh`.
- ✅ **Phipson & Smyth 2010**, *Permutation P-values should never be zero*, Stat. Appl. Genet. Mol. Biol. 9(1). DOI:10.2202/1544-6115.1585. — lissage +1 des p-valeurs de permutation.
- ✅ **Schoppe et al. 2016**, *Measuring the Performance of Neural Models*, Front. Comput. Neurosci. 10:10. DOI:10.3389/fncom.2016.00010. — plafond de bruit (signal-power) (`statistics/noise_ceiling.py`).

## Modèle

- ✅ **TRIBE** — d'Ascoli et al. 2025, *TRIBE: …trimodal brain encoder* (Meta), arXiv:2507.22229. ⚠️ Vérifier la liste d'auteurs et le titre exact à la soumission.

---

**Action avant soumission** : produire `papers/references.bib`, une entrée par citation effectivement utilisée, et remplacer toute citation ⚠️ par une entrée ✅.
