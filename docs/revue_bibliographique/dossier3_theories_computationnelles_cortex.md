# Dossier 3 — TRIBE comme laboratoire virtuel des théories computationnelles du cortex

> **Recadrage de mission.** Ce dossier n'est plus une étude d'interprétabilité de TRIBE. C'est un projet de **neurosciences computationnelles** dont la question est : *quels principes computationnels sont nécessaires et suffisants pour reproduire l'organisation fonctionnelle du cortex humain ?* TRIBE v2 (Meta) n'est qu'un **banc d'essai** : un système qui prédit l'activité corticale au niveau de l'état de l'art, donc dont l'organisation interne *pourrait* refléter des contraintes computationnelles partagées avec le cortex — à condition de le démontrer, pas de le supposer.

---

## Avertissements épistémiques (repris des Dossiers 1–2, contraignent tout le document)

Trois garde-fous structurent chaque analyse. Ils ne sont pas décoratifs : ils déterminent *ce qui est testable* et *ce qui ne l'est pas*.

- **(E1) Trois populations de représentations, jamais à confondre.**
  - **P_enc** — activations des encodeurs de fondation **gelés** (Llama-3.2-3B pour le texte, Wav2Vec-BERT-2.0 pour l'audio, V-JEPA 2 giant pour la vidéo). TRIBE n'apprend rien ici ; ces représentations encodent le contenu sémantique/perceptif riche.
  - **P_fus** — flux résiduel du **transformeur de fusion** de TRIBE (8 couches, d=1024). **C'est la seule partie apprise.** C'est là que vit toute « computation » spécifique à la prédiction cérébrale.
  - **P_bold** — les **1 000 parcelles Schaefer** prédites, image **linéaire** (readout conditionné par sujet) de P_fus.
  - Conséquence : une géométrie observée dans P_bold est *en grande partie* héritée du readout linéaire et de la géométrie du BOLD lui-même ; une géométrie dans P_enc est *héritée des modèles de fondation* (donc dit quelque chose sur eux, pas sur ce que TRIBE a appris). **Le lieu épistémiquement intéressant est P_fus**, et surtout *ce que P_fus ajoute à P_enc*.

- **(E2) Circularité de l'encodage.** TRIBE est entraîné à **refitter le BOLD**. Donc toute structure « déjà dans les données » (corrélations BOLD, organisation rétinotopique, gradients connus) sera reproduite trivialement et **n'a aucune valeur de découverte**. La valeur scientifique vient exclusivement de trois sources : (i) **propriétés émergentes** non imposées par l'objectif (p. ex. une géométrie d'abstraction non triviale apparaissant dans P_fus) ; (ii) **généralisation hors-distribution** (films OOD, sujets/tâches non vus) ; (iii) **comparaison a priori à une théorie** qui prédit une signature *avant* de regarder les données.

- **(E3) Le cortex n'est pas un transformeur.** Toute correspondance est une **métaphore testable**, jamais une identité. Chaque énoncé sera étiqueté **[DÉMONTRÉ]** (sur TRIBE lui-même), **[SUGGÉRÉ]** (sur le cerveau, par analogie outillée) ou **[SPÉCULATIF]** (prédiction nouvelle à tester biologiquement).

---

# ÉTAPE 1 — Les grandes théories computationnelles du cortex

Pour chaque théorie : (a) énoncé précis ; (b) travaux fondateurs ; (c) résultats expérimentaux ; (d) questions ouvertes ; (e) **signatures** géométriques / causales / temporelles / multimodales prédites. Les signatures sont formulées de façon à être **mesurables** par la boîte à outils du dépôt (`src/tribe_interp/`).

Les 15 théories se regroupent en trois familles qui structureront la comparaison (Étape 2) :

- **Famille A — Théories normatives / objectifs** (pourquoi le cortex code ainsi) : Efficient Coding, Predictive Coding, Bayesian Brain, Active Inference, Successor Representations / Predictive Representations.
- **Famille B — Théories du format géométrique** (comment l'information est arrangée) : High-dimensional population coding, Mixed Selectivity, Abstraction geometry, Neural manifolds, Sparse vs distributed coding, Compositional representations.
- **Famille C — Théories de l'architecture / flux** (par où l'information circule) : Hierarchical representations, Communication subspaces, Global Workspace.

---

## 1. Efficient Coding (codage efficace)

**(a) Énoncé.** Le cortex code l'information sensorielle en minimisant la redondance et le coût métabolique sous contrainte de fidélité : la distribution des réponses neuronales est adaptée aux statistiques du monde naturel (maximisation d'information par unité de coût). Forme forte : *infomax* (Linsker) ; forme contrainte : *sparse coding* (un stimulus active peu d'unités) ; forme prédictive : *whitening* / décorrélation temporelle et spatiale.

**(b) Fondateurs.** Attneave (1954) ; Barlow (1961, « redundancy reduction ») ; Linsker (1988, infomax) ; Olshausen & Field (1996, *Nature*, sparse coding → champs récepteurs type V1) ; Bell & Sejnowski (1997, ICA → filtres orientés) ; Simoncelli & Olshausen (2001, revue).

**(c) Résultats.** Les champs récepteurs de V1 émergent de l'optimisation de la parcimonie sur images naturelles ; les non-linéarités de gain (contrast normalization) implémentent une forme de codage efficace adaptatif ; la statistique de réponse rétinienne suit des prédictions infomax (Laughlin 1981 sur la mouche).

**(d) Questions ouvertes.** L'efficient coding est-il un principe *global* (tout le cortex) ou seulement sensoriel précoce ? Comment concilier parcimonie (basse activité) et **haute dimensionnalité** (mixed selectivity) dans le cortex associatif ? Le « coût » optimisé est-il métabolique, de câblage, ou informationnel ?

**(e) Signatures prédites.**
- *Géométrique* : spectre de covariance avec **décorrélation** (whitening partiel) ; parcimonie de population (faible *participation ratio* relatif à la dimension ambiante) ; statistique de réponse à queue lourde.
- *Causale* : ablation des dimensions de faible variance ≈ sans effet (l'info est concentrée).
- *Temporelle* : décorrélation temporelle (prédictive) des réponses.
- *Multimodale* : peu de prédiction directe (théorie surtout unimodale précoce).

---

## 2. Predictive Coding (codage prédictif)

**(a) Énoncé.** Le cortex est une hiérarchie générative : chaque niveau prédit l'activité du niveau inférieur, et seules les **erreurs de prédiction** (résidus non expliqués) sont propagées vers le haut. Les connexions descendantes portent les prédictions, les ascendantes les erreurs. La perception = inférence du modèle génératif minimisant l'erreur.

**(b) Fondateurs.** Rao & Ballard (1999, *Nat. Neurosci.*, extra-classical RF expliqués comme erreurs de prédiction) ; Friston (2005, hierarchical models) ; Spratling (2008). Racines : Helmholtz (inférence inconsciente), MacKay.

**(c) Résultats.** Réponses réduites aux stimuli attendus (*repetition suppression*, *expectation suppression*) ; *mismatch negativity* en MEG/EEG ; surprises sensorielles augmentant le signal BOLD ; signatures de surprise lexicale (*surprisal*) prédisant l'activité langagière (Willems 2016, Heilbron 2022). Controverse sur l'existence de neurones « erreur » dédiés vs. interprétations alternatives.

**(d) Questions ouvertes.** Le predictive coding est-il l'architecture canonique du cortex ou une parmi d'autres ? Où sont physiquement les unités d'erreur vs prédiction (couches corticales) ? Distinction empirique d'avec de simples modèles d'adaptation.

**(e) Signatures prédites.**
- *Géométrique* : représentation explicite d'un **signal d'erreur** (direction codant stimulus − attente) ; suppression de variance pour stimuli prévisibles.
- *Causale* : perturber la prédiction (contexte) doit modifier sélectivement la réponse aux éléments inattendus.
- *Temporelle* : réponse **anticipatoire** ; contenu prédictif sur le futur proche au-delà de l'autocorrélation ; asymétrie passé/futur.
- *Multimodale* : une modalité peut prédire l'autre (la vision réduit l'erreur auditive sur un stimulus congruent).

---

## 3. Bayesian Brain (cerveau bayésien)

**(a) Énoncé.** Le cortex représente et combine des **distributions de probabilité** (et non des estimations ponctuelles), pondérant les sources d'information par leur fiabilité (précision). La perception/décision = inférence bayésienne (postérieur ∝ vraisemblance × prior).

**(b) Fondateurs.** Knill & Pouget (2004, « Bayesian coding hypothesis ») ; Ernst & Banks (2002, fusion visuo-haptique optimale) ; Körding & Wolpert (2004, apprentissage moteur bayésien) ; codes : *probabilistic population codes* (Ma, Beck, Latham, Pouget 2006).

**(c) Résultats.** Intégration multisensorielle quasi-optimale (pondération par fiabilité) ; effets de prior sur la perception (illusions, adaptation) ; corrélats neuronaux de l'incertitude. La forme du *code* (PPC, sampling, distributional) reste débattue.

**(d) Questions ouvertes.** *Comment* la probabilité est-elle codée (PPC linéaire, échantillonnage temporel, codes distribués) ? L'optimalité bayésienne est-elle générale ou limitée à des tâches surapprises ?

**(e) Signatures prédites.**
- *Géométrique* : géométrie de **fusion pondérée par la fiabilité** — la contribution d'une modalité à la représentation jointe augmente avec sa fiabilité (SNR).
- *Causale* : dégrader une modalité (bruit) doit **réduire son poids** dans P_fus / P_bold (réallocation).
- *Temporelle* : intégration de l'évidence dans le temps (accumulation).
- *Multimodale* : **prédiction la plus directe et testable** — la pondération inter-modalités suit la fiabilité relative.

---

## 4. Active Inference (inférence active)

**(a) Énoncé.** Généralisation du predictive coding incluant l'**action** : l'agent minimise l'énergie libre attendue non seulement en mettant à jour ses croyances (perception) mais en agissant pour rendre ses prédictions vraies. Le cerveau est un système en boucle fermée percept-action.

**(b) Fondateurs.** Friston (2010, *Nat. Rev. Neurosci.*, free-energy principle) ; Friston et al. (2017, active inference). Racines : cybernétique, contrôle optimal.

**(c) Résultats.** Cadre largement théorique ; succès en modélisation comportementale (exploration/exploitation, attention) ; corrélats neuronaux discutés mais peu de tests décisifs. Critiques sur la falsifiabilité.

**(d) Questions ouvertes.** Énoncés réellement falsifiables ? Distinction empirique d'avec le contrôle optimal / RL ?

**(e) Signatures prédites.**
- *Causale/temporelle* : signatures de **boucle fermée** (l'action modifie l'entrée future).
- **LIMITE MAJEURE pour TRIBE** : TRIBE est un **encodeur passif** sans action ni boucle. *L'active inference n'est, pour l'essentiel, pas testable dans TRIBE* (voir Étape 3). On ne peut tester que le sous-ensemble « predictive coding » (contenu prédictif), pas la composante active.

---

## 5. Successor Representations & Predictive Representations

**(a) Énoncé.** Le cortex/hippocampe ne code pas l'état présent seul mais une **représentation prédictive** : la *successor representation* (SR) encode l'espérance actualisée des états futurs. Forme générale (predictive representations) : la représentation d'un instant contient l'information sur ce qui va suivre, à différents horizons.

**(b) Fondateurs.** Dayan (1993, SR) ; Stachenfeld, Botvinick & Gershman (2017, *Nat. Neurosci.*, place/grid cells = SR) ; Momennejad et al. (2017). Lien avec la prédiction temporelle (Hasson « hierarchical process memory »).

**(c) Résultats.** Champs de lieu prédictifs (biaisés vers le futur) ; représentations grid expliquées comme eigenvecteurs de la SR ; signatures comportementales de planification SR. En naturaliste, les modèles de langage prédictifs (next-token) alignent fortement le cortex langagier (Schrimpf 2021, Caucheteux 2022, Goldstein 2022) — argument fort pour des **représentations prédictives** corticales.

**(d) Questions ouvertes.** Quels horizons temporels, et comment varient-ils le long de la hiérarchie corticale ? La prédiction est-elle un objectif (cause) ou un sous-produit ?

**(e) Signatures prédites.**
- *Géométrique* : directions codant des **états futurs** décodables depuis l'instant présent.
- *Temporelle* : **horizon prédictif croissant** le long de la hiérarchie (fenêtres temporelles longues en cortex associatif — lien direct avec Hasson/Honey).
- *Multimodale* : prédiction cross-modale (le son prédit l'image suivante).

---

## 6. High-dimensional population coding (codage de population haute dimension)

**(a) Énoncé.** Le code cortical exploite un **grand nombre de dimensions** : la dimensionnalité du code croît avec la complexité des stimuli/tâches, ce qui maximise la **séparabilité** (capacité à lire n'importe quelle variable par un décodeur linéaire). S'oppose à la vision « tout est basse dimension ».

**(b) Fondateurs.** Rigotti et al. (2013, *Nature*) ; Fusi, Miller & Rigotti (2016, *Curr. Opin. Neurobiol.*) ; **Stringer et al. (2019, *Nature*)** : la représentation visuelle de la souris suit un **spectre de covariance en loi de puissance** d'exposant ≈ 1 (limite de différentiabilité : aussi haute dimension que possible tout en restant lisse).

**(c) Résultats.** Spectre en loi de puissance (Stringer) reproduit à grande échelle (10⁴ neurones) ; dimensionnalité corrélée à la performance de tâche ; haute dimension en PFC pendant des tâches cognitives.

**(d) Questions ouvertes.** L'exposant ≈ 1 est-il universel à travers aires/espèces/modalités ? Comment réconcilier haute dimension *et* manifolds basse dimension (point 9) ? Quel rôle causal de la haute dimension ?

**(e) Signatures prédites.**
- *Géométrique* : **loi de puissance** du spectre (exposant α, `powerlaw_exponent`), *participation ratio* élevé, **shattering dimensionality** élevée.
- *Causale* : la performance de décodage de variables arbitraires dépend des dimensions de variance intermédiaire.
- *Multimodale* : la dimensionnalité augmente avec le nombre de modalités intégrées.

---

## 7. Mixed Selectivity (sélectivité mixte)

**(a) Énoncé.** Les neurones du cortex associatif (PFC) ne codent pas une seule variable mais des **conjonctions non linéaires** de variables (sélectivité mixte *non linéaire*). Cette non-linéarité est ce qui engendre la haute dimensionnalité et permet à un lecteur linéaire de séparer des conditions arbitraires.

**(b) Fondateurs.** Rigotti et al. (2013, *Nature*) ; Fusi et al. (2016) ; Raposo, Kaufman & Churchland (2014, sélectivité mixte en cortex pariétal).

**(c) Résultats.** En PFC, la composante de variance liée aux **interactions** prédit la performance ; sa perte (essais erronés) corrèle avec l'effondrement de la dimensionnalité. Sélectivité mixte ubiquitaire dès qu'une tâche combine plusieurs variables.

**(d) Questions ouvertes.** La sélectivité mixte est-elle *structurée* (pas purement aléatoire) ? Comment coexiste-t-elle avec l'abstraction (point 8) — apparent paradoxe expressivité/généralisation ?

**(e) Signatures prédites.**
- *Géométrique* : fraction élevée de variance d'**interaction** par unité (`nonlinear_mixed_selectivity_index`) ; haute shattering dimensionality.
- *Causale* : ablation des directions à forte sélectivité mixte → chute du décodage de conjonctions (`exp007`).
- *Multimodale* : unités/directions codant **vision × audio**, **émotion × mouvement**, etc.

---

## 8. Abstraction geometry (géométrie de l'abstraction)

**(a) Énoncé.** Au-delà de la séparabilité, le cortex peut représenter les variables sous un **format abstrait/factorisé** : une variable est codée de façon à **généraliser** à des conditions jamais associées (un décodeur entraîné sur certaines conditions transfère aux autres). Mesure : **CCGP** (cross-condition generalization performance). Bernardi et al. montrent que le cortex combine *simultanément* haute dimension (expressivité) **et** abstraction (généralisation) — un compromis géométrique non trivial.

**(b) Fondateurs.** **Bernardi et al. (2020, *Cell*)** (PFC/HPC/ACC singe & humain) ; B-rcode théorique : Bernardi, Fusi. Lien avec *disentanglement* (Higgins), *factorized codes*.

**(c) Résultats.** En PFC humain (single-unit), variables de tâche codées avec CCGP > chance **et** shattering dimensionality élevée ; géométrie en « parallélogramme » (translation partagée entre conditions).

**(d) Questions ouvertes.** **Jamais cartographié sur tout le cortex humain en naturaliste multimodal** (impossible en single-unit whole-brain). Comment l'abstraction varie-t-elle le long du gradient cortical unimodal→transmodal ? Le compromis abstraction/expressivité est-il optimisé ?

**(e) Signatures prédites.**
- *Géométrique* : **CCGP élevé** (`ccgp`) avec géométrie factorisée ; coexistence CCGP haut + SD haute = signature distinctive.
- *Causale* : ablation d'une direction abstraite → perte de généralisation *sans* perte de séparabilité locale.
- *Multimodale* : variables abstraites **partagées** entre modalités (CCGP cross-modal : entraîner décodeur en vision, tester en audio).

---

## 9. Neural manifolds (variétés neuronales)

**(a) Énoncé.** L'activité de population est confinée à une **variété de basse dimension** intrinsèque (manifold) reflétant la structure latente de la tâche/du stimulus. La computation = trajectoires sur le manifold ; ce manifold est **préservé** à travers temps/sujets (alignable par rotation).

**(b) Fondateurs.** Gallego et al. (2017, 2018, 2020, *Nat. Neurosci.* — manifolds moteurs stables) ; Churchland et al. (2012, dynamique rotationnelle M1) ; Chung & Abbott (2021, revue géométrie).

**(c) Résultats.** Manifolds moteurs stables sur des années ; alignables entre individus (BCI cross-subject) ; dynamique de population à basse dimension pendant des tâches structurées.

**(d) Questions ouvertes.** Tension avec la haute dimension (point 6) : manifold basse dimension *vs* spectre en loi de puissance — question de l'échelle/régime. Universalité des manifolds en naturaliste (non contraint) ?

**(e) Signatures prédites.**
- *Géométrique* : **dimension intrinsèque** faible (`twonn_intrinsic_dimension`) relative à l'ambiante ; structure non linéaire.
- *Multimodale/inter-sujets* : **alignabilité** par Procrustes (`manifold_alignment`) entre sujets — testable via les readouts par sujet de TRIBE.
- *Temporelle* : trajectoires lisses et reproductibles.

---

## 10. Sparse vs distributed coding (codage parcimonieux vs distribué)

**(a) Énoncé.** Débat sur le **niveau de distribution** du code : *local/sparse* (peu d'unités actives par concept, « grand-mère ») vs *dense/distribué* (chaque concept = patron sur beaucoup d'unités). Position dominante : codage distribué mais avec parcimonie variable.

**(b) Fondateurs.** Barlow (sparse) ; Hinton (1986, distributed representations) ; Quiroga et al. (2005, « concept cells » hippocampiques, argument sparse) ; Haxby et al. (2001, *Science*, codage distribué objet en cortex ventral).

**(c) Résultats.** Cortex ventral : codage **distribué** (Haxby) ; hippocampe : cellules très sélectives (Quiroga). La parcimonie varie selon l'aire et la profondeur hiérarchique.

**(d) Questions ouvertes.** Gradient de distribution le long de la hiérarchie/modalités ? Distribution croissante ou décroissante au fil du traitement ?

**(e) Signatures prédites.**
- *Géométrique* : **parcimonie de population/vie** (kurtosis des activations) ; *participation ratio* ; nombre de dimensions par concept (linear probe sur 1 vs k directions).
- *Causale* : robustesse à l'ablation aléatoire (distribué) vs fragilité (local).
- *Multimodale* : distribution potentiellement différente par modalité.

---

## 11. Compositional representations (représentations compositionnelles)

**(a) Énoncé.** Les représentations complexes sont **construites par combinaison** (souvent quasi-additive/algébrique) de primitives réutilisées : `roi = base + couronne`, `king − man + woman ≈ queen`. Réutilisation de directions à travers concepts.

**(b) Fondateurs.** Fodor & Pylyshyn (1988, systématicité) ; Mikolov (2013, analogies vectorielles) ; Higgins et al. (disentanglement) ; en neuro : géométrie factorisée (Bernardi), *compositional codes* dans la navigation (grid cells).

**(c) Résultats.** Analogies vectorielles dans les espaces de plongement ; codes factorisés en PFC ; structure compositionnelle dans le langage cortical (Caucheteux 2021, composition syntaxique).

**(d) Questions ouvertes.** Le cortex est-il additif (combinaison linéaire) ou compositionnel non linéaire ? Quelles primitives, et sont-elles partagées entre domaines/modalités ?

**(e) Signatures prédites.**
- *Géométrique* : **directions réutilisées** entre concepts (vecteurs de différence parallèles, `principal_angles`/`subspace_overlap`) ; **additivité** (la représentation d'une combinaison ≈ somme des parties).
- *Causale* : ablation d'une primitive affecte tous les concepts qui la réutilisent.
- *Multimodale* : primitives partagées vision/langage (direction « mouvement » commune).

---

## 12. Hierarchical representations (représentations hiérarchiques)

**(a) Énoncé.** Le cortex est organisé en **hiérarchie** de traitement : complexité, taille de champ récepteur et **échelle temporelle** d'intégration croissent du sensoriel primaire vers le cortex transmodal (gradient principal). Les modèles profonds alignent le cortex hiérarchiquement (couches précoces→aires précoces).

**(b) Fondateurs.** Hubel & Wiesel (V1) ; Felleman & Van Essen (1991, hiérarchie anatomique) ; Hasson et al. (2008, 2015, fenêtres temporelles) ; **Margulies et al. (2016, *PNAS*, gradient principal** unimodal→transmodal) ; Yamins & DiCarlo (2014, CNN↔cortex ventral) ; Huth et al. (2016, gradients sémantiques).

**(c) Résultats.** Correspondance couche-profondeur robuste en vision (Brain-Score) et langage ; gradient de fenêtres temporelles (TR court en A1/V1, long en DMN/PFC) ; gradient principal de connectivité (Margulies).

**(d) Questions ouvertes.** La hiérarchie est-elle strictement feedforward ou profondément récurrente/descendante ? Le gradient est-il continu ou discret ? Quel principe *engendre* le gradient ?

**(e) Signatures prédites.**
- *Géométrique* : monotonie de métriques (dimension, abstraction, sémantique) le long des **couches** de P_fus et le long du **gradient** de P_bold.
- *Temporelle* : **fenêtres temporelles croissantes** (réceptivité au passé) en profondeur (lien avec point 5).
- *Multimodale* : convergence multimodale croissante vers le transmodal.

---

## 13. Communication subspaces (sous-espaces de communication)

**(a) Énoncé.** Quand une aire A influence une aire B, elle ne transmet pas toute son activité : la communication passe par un **sous-espace** dédié (un sous-ensemble de dimensions de A est lu par B). Le routage est sélectif et dimension-spécifique.

**(b) Fondateurs.** **Semedo et al. (2019, *Neuron*)** (V1→V2, regression sous-espace) ; Kohn et al. (2020, revue) ; lien *communication through coherence* (Fries).

**(c) Résultats.** V1→V2 : la prédiction inter-aire passe par un sous-espace de dimension réduite, distinct du sous-espace de plus grande variance de V1 ; sous-espaces de communication partiellement orthogonaux à la dynamique locale.

**(d) Questions ouvertes.** Généralité au-delà des paires d'aires visuelles ? Comment les sous-espaces sont-ils sélectionnés dynamiquement (attention) ? Sous-espaces de communication *multimodaux* ?

**(e) Signatures prédites.**
- *Géométrique* : la variance d'une population qui **prédit** une cible vit dans un **sous-espace de basse dimension** non aligné au sous-espace de plus grande variance (`principal_angles`, regression sous-espace).
- *Causale* : ablation du sous-espace de communication → perte sélective de l'influence sur la cible.
- *Multimodale* : sous-espaces dédiés au transfert vision↔audio↔langage dans P_fus.

---

## 14. Global Workspace (espace de travail global)

**(a) Énoncé.** L'information devient « consciente »/globalement disponible lorsqu'elle est diffusée à un **espace de travail global** via des neurones à longue portée (surtout fronto-pariétaux) ; *ignition* non linéaire (transition tout-ou-rien). Théorie de l'accès/intégration globale.

**(b) Fondateurs.** Baars (1988) ; Dehaene, Kerszberg & Changeux (1998, *PNAS*, GNW) ; Mashour et al. (2020, revue).

**(c) Résultats.** *Ignition* P3b / amplification tardive non linéaire au seuil de conscience ; connectivité fronto-pariétale lors de l'accès conscient ; intégration globale comme marqueur d'état de conscience.

**(d) Questions ouvertes.** Largement liée à conscience/attention — **difficilement testable dans un encodeur passif sans manipulation d'état attentionnel**. Signature géométrique d'un « workspace » dans un modèle d'encodage ?

**(e) Signatures prédites.**
- *Géométrique* : existence d'un **hub** / sous-espace partagé de haute connectivité intégrant toutes les modalités (broadcast).
- *Causale* : ablation du hub → effet diffus et global (vs local).
- *Multimodale* : sous-espace commun où toutes modalités convergent — **partiellement testable** comme « hub d'intégration » dans P_fus (sans la composante conscience).

---

## 15. Bayesian/Efficient — synthèse normative & autres géométries

Deux compléments transversaux souvent discutés :

**15a. Géométries non euclidiennes (hyperbolique).** Hypothèse que les hiérarchies conceptuelles sont mieux représentées en **géométrie hyperbolique** (croissance exponentielle du volume → arbres). Fondateurs : Nickel & Kiela (2017, plongements hyperboliques) ; en neuro : Zhou et al. (2018, olfaction hyperbolique). *Signature* : meilleure préservation des distances par plongement hyperbolique que euclidien ; courbure négative estimée. **Testable** sur P_enc/P_fus via comparaison d'ajustement euclidien vs hyperbolique (extension future du module `manifolds`).

**15b. Principe normatif unificateur.** Plusieurs théories (efficient, predictive, bayesian) sont des cas d'un même principe : **optimiser un objectif sous contrainte de ressources**. C'est le pivot conceptuel de l'Étape 4.

---

# ÉTAPE 2 — Comparaison des théories

## 2.1 Compatibilités, concurrences, prédictions divergentes

**Relations de compatibilité (théories qui s'emboîtent) :**
- Predictive Coding ⊂ Active Inference ⊂ Bayesian Brain (emboîtement normatif croissant : prédiction → prédiction+action → inférence probabiliste générale).
- Successor/Predictive Representations = instanciation temporelle du Predictive Coding (objectif prédictif).
- Mixed Selectivity → High-dimensional coding (la non-linéarité *engendre* la haute dimension) ; ces deux sont **mécaniquement liées**.
- Abstraction geometry **complète** (et tend en tension avec) high-dim coding : c'est le *compromis* expressivité/généralisation.
- Compositional ⊂ Abstraction (la compositionnalité est une forme structurée d'abstraction factorisée).
- Hierarchical + Communication subspaces = architecture cohérente (hiérarchie = quoi ; sous-espaces = comment ça circule).
- Efficient Coding est largement **orthogonal** aux théories de format (peut coexister avec haute ou basse dimension selon le régime).

**Concurrences / tensions réelles :**
- **Neural manifolds (basse dim) ↔ High-dimensional coding (loi de puissance).** Tension centrale : le code est-il fondamentalement basse ou haute dimension ? (Probablement dépend de l'échelle de mesure et du régime tâche vs naturaliste.)
- **Sparse/local ↔ distributed.** Concurrence classique sur le niveau de distribution.
- **Mixed selectivity (expressivité) ↔ Abstraction (généralisation).** Apparemment opposées ; Bernardi montre qu'elles **coexistent** — d'où le compromis à expliquer.
- **Global Workspace (intégration centralisée par hub) ↔ Communication subspaces (routage distribué pair-à-pair).** Deux architectures d'intégration concurrentes.
- **Predictive coding (erreur propagée) ↔ Efficient coding (info maximale).** Objectifs normatifs différents (minimiser surprise vs maximiser info), prédictions de réponse parfois opposées (suppression vs amplification).

## 2.2 Tableau comparatif des signatures

| # | Théorie | Signature **géométrique** | Signature **causale** (ablation) | Signature **temporelle** | Signature **multimodale** | Prédiction **falsifiable** |
|---|---------|---------------------------|----------------------------------|---------------------------|---------------------------|----------------------------|
| 1 | Efficient Coding | Décorrélation/whitening ; parcimonie ; queue lourde | Dims faible variance ablation-neutres | Décorrélation temporelle | (peu) | Spectre décorrélé ; sinon réfutée |
| 2 | Predictive Coding | Direction d'erreur explicite ; suppression si attendu | Perturber contexte → effet sur l'inattendu | Réponse anticipatoire ; asymétrie passé/futur | 1 modalité prédit l'autre | Pas de signal d'erreur/anticipation → réfutée |
| 3 | Bayesian Brain | Fusion pondérée par fiabilité | Dégrader modalité → baisse son poids | Accumulation d'évidence | **Poids ∝ fiabilité relative** | Poids insensible à la fiabilité → réfutée |
| 4 | Active Inference | (boucle fermée) | Action modifie entrée future | Boucle percept-action | — | **Non testable dans TRIBE (passif)** |
| 5 | Successor/Predictive Rep. | Directions d'états futurs | — | **Horizon prédictif ↗ hiérarchie** | Prédiction cross-modale | Pas de contenu prédictif futur → réfutée |
| 6 | High-dim coding | **Loi de puissance** α≈1 ; PR élevé ; SD haute | Décodage dépend des dims intermédiaires | — | Dim ↗ avec #modalités | Spectre non power-law / SD basse → réfutée |
| 7 | Mixed Selectivity | Variance d'interaction élevée (NMSI) | Ablation dims mixtes → chute conjonctions | — | Unités vision×audio | NMSI≈0 → réfutée |
| 8 | **Abstraction geometry** | **CCGP haut + SD haute** ; parallélogrammes | Ablation dir. abstraite → perte généralisation | — | **CCGP cross-modal** | CCGP≈chance → réfutée |
| 9 | Neural manifolds | Dim intrinsèque basse ; non-linéaire | — | Trajectoires lisses | **Alignabilité inter-sujets (Procrustes)** | Manifolds non alignables → réfutée |
| 10 | Sparse vs distributed | Parcimonie/PR ; #dims par concept | Robustesse (distrib.) vs fragilité (local) | — | Distribution par modalité | — |
| 11 | Compositional | Directions réutilisées ; additivité | Ablation primitive → effet multi-concepts | — | Primitives partagées | Non-additivité totale → réfutée |
| 12 | Hierarchical | Monotonie métriques le long couches/gradient | — | **Fenêtres temporelles ↗** | Convergence multimodale ↗ transmodal | Pas de gradient monotone → réfutée |
| 13 | Communication subspaces | Sous-espace prédictif ⟂ sous-espace haute variance | Ablation sous-espace → perte influence ciblée | — | Sous-espaces transfert cross-modal | Communication = sous-espace principal → réfutée |
| 14 | Global Workspace | Hub/sous-espace partagé global | Ablation hub → effet diffus global | Ignition non linéaire | Convergence toutes modalités | Pas de hub intégrateur → réfutée (volet conscience non testable) |
| 15a | Hyperbolique | Meilleur ajustement hyperbolique qu'euclidien | — | — | — | Euclidien ≥ hyperbolique → réfutée |

**Lecture du tableau pour la suite.** Les signatures les plus **discriminantes et mesurables sans boucle d'action** sont : *loi de puissance* (#6), *CCGP/SD* (#8 + #6/#7), *poids par fiabilité* (#3), *horizon prédictif* (#5/#12), *alignabilité* (#9), *sous-espaces de communication* (#13). Ce sont les piliers du programme (Étape 5).

---

# ÉTAPE 3 — TRIBE comme banc d'essai : testabilité théorie par théorie

Rappel des leviers disponibles dans TRIBE :
- **Représentations** : P_enc (gelé), P_fus (8 couches × d=1024, **objet d'étude**), P_bold (1000 parcelles).
- **Perturbations** : ablation/patching de directions dans P_fus, **modality dropout** (couper une modalité), dégradation de modalité (bruit, baisse SNR), conditionnement sujet (échanger/ablation du subject embedding).
- **Conditions** : segments de films annotés (présence visage/parole/objet/scène/action/émotion/musique…), films **OOD**, 4 sujets.
- **Métriques** : tout `src/tribe_interp/` (dimensionality, RSA/CKA, CCGP/SD, NMSI, additivity/synergy, communication subspaces, manifold alignment, block-permutation/FDR/bootstrap).

| # | Théorie | Représentation(s) | Analyses | Ablations | Métriques | Contrôles | **Testable ?** |
|---|---------|-------------------|----------|-----------|-----------|-----------|----------------|
| 1 | Efficient Coding | P_enc & P_fus | spectre, parcimonie | — | PR, kurtosis, α | comparer P_enc vs P_fus (E1) | **Partiel** : descriptif, peu discriminant (héritage P_enc) |
| 2 | Predictive Coding | P_fus | décodage futur, suppression | perturber contexte temporel | R² futur vs autocorr | surrogate autocorr-matched | **Partiel** (contenu prédictif, pas l'architecture d'erreur) |
| 3 | **Bayesian Brain** | P_fus, P_bold | poids modalité vs SNR | **dégradation SNR par modalité** | Δpoids, synergy/additivity | bruit apparié ; plafond de bruit | **OUI** (volet fusion pondérée) |
| 4 | Active Inference | — | — | — | — | — | **NON** (TRIBE passif, pas de boucle) |
| 5 | **Successor/Predictive Rep.** | P_fus (par couche) | décodage d'états futurs multi-horizons | — | horizon prédictif | surrogate autocorr ; OOD | **OUI** (contenu prédictif & gradient) |
| 6 | **High-dim coding** | P_fus (par couche), P_bold | spectre, PR, SD | — | α, PR, SD | block-perm ; P_enc baseline | **OUI** (émergent si P_fus ≠ P_enc) |
| 7 | **Mixed Selectivity** | P_fus | ANOVA interactions, NMSI | ablation dims mixtes | NMSI, SD | modèle additif nul | **OUI** |
| 8 | **Abstraction geometry** | P_fus, P_bold | CCGP, SD, parallélogramme | ablation dir. abstraite | CCGP, SD | shuffle null ; OOD ; P_enc | **OUI — pilier** |
| 9 | **Neural manifolds** | P_fus, P_bold (par sujet) | dim intrinsèque, Procrustes | — | TwoNN, alignment | inter-sujets ; OOD | **OUI** (alignabilité = test inter-sujets via readouts) |
| 10 | Sparse vs distributed | P_fus (par couche/modalité) | parcimonie, #dims/concept | ablation aléatoire | PR, kurtosis | par modalité | **OUI** (descriptif) |
| 11 | Compositional | P_fus | directions réutilisées, additivité | ablation primitive | overlap, additivity | — | **OUI** (mais risque circularité P_enc) |
| 12 | **Hierarchical** | P_fus (couches), P_bold (gradient) | monotonie, fenêtres temporelles | — | métriques vs profondeur/gradient | gradient Margulies a priori | **OUI — épine dorsale** |
| 13 | **Communication subspaces** | P_fus (inter-couches), P_bold | regression sous-espace, angles | ablation sous-espace | principal angles, var. prédictive | sous-espace aléatoire | **OUI** (volet routage) |
| 14 | Global Workspace | P_fus | hub d'intégration multimodale | ablation hub | overlap, synergy | — | **Partiel** (hub oui, conscience non) |
| 15a | Hyperbolique | P_enc, P_fus | ajustement euclidien vs hyperbolique | — | distorsion de plongement | — | **Partiel** (extension future) |

## 3.1 Ce que TRIBE **peut** tester (synthèse)
- **Format géométrique** du code appris (dimension, abstraction, sélectivité mixte, manifolds) — **et son émergence** (P_fus vs P_enc) et son **organisation hiérarchique** (couches, gradient).
- **Fusion multimodale** : additivité/synergie, pondération par fiabilité (bayésien), sous-espaces partagés.
- **Contenu prédictif** temporel (volet predictive/successor) et son gradient.
- **Causalité représentationnelle** par ablation de directions/sous-espaces et par modality dropout.

## 3.2 Ce que TRIBE **ne peut pas** tester
- **Active inference / boucle percept-action** (#4) : TRIBE est passif.
- **Conscience / ignition** du Global Workspace (#14) : pas d'état attentionnel manipulable, pas de seuil de conscience.
- **L'architecture biophysique** du predictive coding (couches corticales d'erreur vs prédiction, neuromodulation) : seul le *contenu* prédictif est accessible, pas le mécanisme.
- **La causalité biologique** : toute conclusion reste **[SUGGÉRÉ]** jusqu'à validation expérimentale (ECoG/7T/MEG). TRIBE ne *démontre* que sur lui-même (E3).
- **Au-delà du BOLD** : résolution temporelle (TR ~1.5 s) et spatiale (parcelles) plafonnent ; pas d'accès au spiking individuel.

---

# ÉTAPE 4 — LA question fondamentale

## 4.1 Formulation

> **Le cortex optimise-t-il un compromis géométrique entre *expressivité* (haute dimension / sélectivité mixte) et *abstraction* (généralisation / factorisation), et ce compromis est-il organisé le long de la hiérarchie corticale par les contraintes de la prédiction multimodale naturaliste ?**

En une phrase pour un titre : **« Un principe de compromis expressivité–abstraction gouverne la géométrie des représentations le long de la hiérarchie corticale. »**

## 4.2 Pourquoi cette question (et pas une autre)

1. **Elle unifie la Famille B entière.** High-dim coding (#6), mixed selectivity (#7), abstraction (#8), manifolds (#9), sparse/distributed (#10), compositional (#11) ne sont pas 6 sujets : ce sont **les deux faces (expressivité vs généralisation) d'un seul compromis géométrique** + sa réalisation hiérarchique. Bernardi et al. (2020) ont posé le compromis au niveau *single-unit PFC* ; **personne ne l'a cartographié sur tout le cortex humain en naturaliste multimodal** (impossible faute d'enregistrements single-unit whole-brain).

2. **Elle est ancrée dans une découverte fondatrice solide** (Bernardi 2020, *Cell*) et une métrique **non circulaire et translationnellement valide** : CCGP et SD se calculent **à l'identique** sur un modèle et sur une population neuronale. Une carte produite dans TRIBE devient donc **une prédiction directement testable en ECoG/7T** — ce qui satisfait l'exigence « découvrir une question que l'interprétabilité permettrait d'aborder pour la première fois ».

3. **Elle contourne la circularité (E2).** CCGP/SD ne sont pas un refit trivial du BOLD : ce sont des propriétés *émergentes* de la géométrie de P_fus, validables hors-distribution. On compare en plus à une **théorie a priori** (le compromis prédit *où* sur le gradient l'abstraction doit dominer).

4. **Elle absorbe les autres familles comme axes explicatifs, pas comme rivales :**
   - *Famille A (normatif)* fournit le **pourquoi** : la prédiction multimodale naturaliste (#2/#5) est l'objectif qui *force* le compromis (un code qui doit prédire de multiples flux à divers horizons doit être expressif **et** généralisant).
   - *Famille C (architecture)* fournit le **où/comment** : la hiérarchie (#12) organise le compromis le long du gradient ; les sous-espaces de communication (#13) et l'intégration multimodale (#3/#14) en sont les mécanismes de transport.
   - Le fil conducteur : **un objectif (prédiction multimodale) + une contrainte (ressources) ⇒ une géométrie (compromis expressivité/abstraction) ⇒ organisée par une architecture (hiérarchie).**

5. **Elle est falsifiable de façon nette.** Si l'abstraction (CCGP) ne varie pas le long du gradient, ou si expressivité et abstraction ne se dissocient pas, ou si la géométrie de P_fus ≈ P_enc (rien d'émergent), la thèse centrale tombe.

## 4.3 Hypothèses falsifiables maîtresses

- **H1 (émergence)** : P_fus présente une géométrie expressivité/abstraction **non héritée** de P_enc (Δ mesurable, OOD-robuste). *Réfutation* : CCGP/SD(P_fus) ≈ CCGP/SD(P_enc).
- **H2 (gradient)** : le long des couches de P_fus et du gradient cortical (P_bold), **l'abstraction (CCGP) croît** vers le transmodal tandis que **l'expressivité brute (SD)** suit un profil distinct (compromis, pas simple corrélation). *Réfutation* : pas de monotonie / CCGP et SD parfaitement colinéaires.
- **H3 (objectif)** : le compromis dépend de la **prédiction multimodale** : un TRIBE entraîné en unimodal, ou avec objectif dégradé, déplace le compromis. *Réfutation* : invariance à l'objectif.
- **H4 (causalité représentationnelle)** : ablater les directions « abstraites » détruit la **généralisation** (CCGP) sans détruire la séparation locale ; ablater les directions « mixtes » fait l'inverse (double dissociation). *Réfutation* : ablations interchangeables.
- **H5 (prédiction biologique)** [SPÉCULATIF] : la carte corticale de CCGP/SD prédite par TRIBE se retrouve en ECoG/7T humain (gradient d'abstraction). *Réfutation* : absence de gradient d'abstraction biologique.

---

# ÉTAPE 5 — Programme de recherche

Une question, **cinq études** emboîtées (chacune = un papier potentiel), du socle vers la prédiction biologique. Chaque étude répond à une sous-question de la question fondamentale.

### Étude 0 (socle, non publiable seul) — Plateforme & reproduction TRIBE
- **But** : reproduire un TRIBE entraînable, extraire P_enc/P_fus/P_bold, valider le pipeline + boîte à outils (ce dépôt).
- **Livrable** : `tribe_interp` runnable end-to-end (fait, sur données synthétiques ; à brancher sur CNeuroMod).

### Étude 1 — *L'émergence d'une géométrie expressivité/abstraction dans un encodeur cérébral multimodal* (H1)
- **Sous-question** : TRIBE apprend-il une géométrie que les encodeurs gelés n'ont pas ?
- **Représentations** : P_enc vs P_fus (par couche). **Métriques** : α (power-law), PR, SD, CCGP. **Contrôles** : block-permutation, OOD, baseline P_enc.
- **Expériences repo** : `exp002_geometry`, `exp003_ccgp`.
- **Cible** : CCN ; workshop NeurIPS/ICLR (UniReps, NeuroAI).

### Étude 2 — *Un gradient cortical d'abstraction en naturaliste multimodal* (H2) — **étude phare**
- **Sous-question** : où, sur le cortex, l'abstraction domine-t-elle l'expressivité ?
- **Représentations** : P_fus (couches) + **P_bold par parcelle**, régressé sur le **gradient principal de Margulies**. **Métriques** : CCGP/SD par parcelle, profils le long du gradient. **Contrôles** : gradient a priori, shuffle, OOD, plafond de bruit.
- **Cible** : **Neuron / Nature Neuroscience / Imaging Neuroscience** (carte corticale nouvelle) + CCN.

### Étude 3 — *La prédiction multimodale comme cause du compromis* (H3)
- **Sous-question** : quel objectif d'entraînement engendre cette géométrie ?
- **Méthode** : ré-entraîner des variantes (unimodal, bimodal, sans prédiction temporelle, modality dropout fort/faible) et mesurer le déplacement du compromis. **Métriques** : CCGP/SD, synergy/additivity (`exp004`, `exp005`).
- **Cible** : **NeurIPS / ICLR** (résultat normatif « objectif ⇒ géométrie »).

### Étude 4 — *Causalité représentationnelle : double dissociation abstraction/expressivité* (H4)
- **Sous-question** : ces dimensions sont-elles causalement distinctes ?
- **Méthode** : ablation/patching ciblé de directions abstraites vs mixtes vs sous-espaces de communication ; modality dropout. **Métriques** : Δ CCGP vs Δ SD vs Δ prédiction BOLD (`exp007`).
- **Cible** : **NeurIPS / ICLR** (volet interprétabilité causale) + CCN.

### Étude 5 — *De TRIBE au cerveau : une prédiction testable du gradient d'abstraction* (H5) [SPÉCULATIF]
- **Sous-question** : la carte prédite tient-elle dans des données neuronales indépendantes ?
- **Méthode** : confronter la carte CCGP/SD à des jeux ECoG/7T existants ou proposés ; protocole expérimental pour neuroscientifiques.
- **Cible** : **Nature Neuroscience / PNAS** (perspective + validation) ; collaboration expérimentale.

**Graphe de dépendances** : 0 → 1 → 2 ; 1 → 3 ; 2 → 4 → 5. Études 1–2 prioritaires (socle empirique), 3–4 à fort potentiel ML, 5 à fort impact neuro.

---

# Feuille de route pluriannuelle & liste priorisée

## Liste priorisée des expériences (potentiel de publication)

| Rang | Expérience (repo) | Étude | Hypothèse | Métriques clés | Effort | Risque circularité | Venue cible | Impact |
|------|-------------------|-------|-----------|----------------|--------|--------------------|-------------|--------|
| 1 | `exp003_ccgp` + `exp002_geometry` sur P_fus/P_enc | 1 | H1 | CCGP, SD, α, PR | Moyen | Faible (émergence) | CCN / workshop | Élevé |
| 2 | CCGP/SD par parcelle vs gradient | 2 | H2 | CCGP, SD, profil gradient | Élevé | Moyen (mitigé OOD) | Neuron / Nat. Neuro | **Très élevé** |
| 3 | `exp005_multimodal` (fiabilité/synergie) | 2/3 | H3 (bayésien) | synergy, Δpoids/SNR | Moyen | Faible | NeurIPS / ICLR | Élevé |
| 4 | Ré-entraînement variantes d'objectif | 3 | H3 | CCGP/SD vs objectif | **Élevé** (GPU) | Faible | NeurIPS / ICLR | Élevé |
| 5 | `exp007_ablation` (double dissociation) | 4 | H4 | ΔCCGP vs ΔSD | Moyen | Faible | NeurIPS / ICLR | Élevé |
| 6 | `exp006_predictive_coding` (horizon) | 1/2 | H2/#5 | R² futur, asymétrie | Moyen | Moyen | CCN / workshop | Moyen |
| 7 | `manifold_alignment` inter-sujets | (satellite) | #9 | Procrustes | Faible | Faible | CCN | Moyen |
| 8 | Communication subspaces inter-couches | 4 | #13 | principal angles | Moyen | Faible | workshop | Moyen |

## Calendrier indicatif (≈ 3 ans)

- **Phase I (0–6 mois)** — Étude 0 + Étude 1. Brancher CNeuroMod, reproduire TRIBE, valider toolbox sur données réelles, premier résultat émergence (rangs 1). → soumission workshop/CCN.
- **Phase II (6–15 mois)** — Étude 2 (phare). Carte corticale CCGP/SD vs gradient, OOD, plafond de bruit (rang 2, 3). → soumission Neuron/Nature Neuro.
- **Phase III (15–27 mois)** — Études 3 & 4. Ré-entraînements d'objectif + ablations causales (rangs 4, 5, 8). → 1–2 soumissions NeurIPS/ICLR.
- **Phase IV (27–36 mois)** — Étude 5. Confrontation biologique + perspective (rang 6, 7 en support). → Nature Neuro/PNAS + collaboration ECoG/7T.

## Risques principaux & mitigations
- **Circularité (E2)** → toujours P_fus vs P_enc, OOD, théorie a priori, métriques non-refit (CCGP/SD).
- **Plafond de bruit BOLD** → normaliser par noise ceiling ; block-permutation pour l'autocorrélation.
- **4 sujets seulement** → inter-sujets traité comme réplication, pas comme population ; bootstrap par session.
- **Coût ré-entraînement (Étude 3)** → commencer avec le `tribe_small` (CPU) puis `tribe_full` (GPU) ; variantes minimales.
- **Sur-interprétation (E3)** → étiquetage systématique DÉMONTRÉ/SUGGÉRÉ/SPÉCULATIF.

---

# PARTIE VI — Réflexion : vers un cadre unifié des théories computationnelles du cortex

> Cette partie ne résume plus la littérature : elle prend position. Elle répond aux cinq questions de réflexion (principe unificateur ; concurrence vs niveaux ; cadre unifié ; prédictions uniques discriminantes ; testabilité réelle par TRIBE vs autres modèles/données) et fait émerger une **nouvelle question fondamentale**. Chaque thèse est étiquetée [DÉMONTRÉ] / [SUGGÉRÉ] / [SPÉCULATIF].

## VI.1 — Existe-t-il un principe computationnel unificateur ? (Q1)

**Thèse.** Oui — un seul principe normatif engendre *comme conséquences géométriques nécessaires* la mixed selectivity, le codage distribué, les manifolds, la géométrie de l'abstraction, la compositionnalité, l'intégration multimodale, la hiérarchie et les fenêtres temporelles :

> **Le cortex apprend un modèle prédictif hiérarchique du flux sensoriel multimodal, et code l'information de façon à maximiser l'information *prédictive* (sur le futur, à travers les modalités) sous contrainte de ressources (bruit, métabolisme, câblage, capacité de lecture linéaire en aval).**

Ce principe est le **goulot d'étranglement prédictif** (*predictive information bottleneck*) : conserver l'information du passé/d'une modalité **utile pour prédire** le futur/les autres modalités, en jeter le reste. Formellement, maximiser `I(représentation ; futur multimodal)` sous une pénalité sur `I(entrée ; représentation)` (capacité) — un objectif de type *rate-distortion / information bottleneck* dont l'efficient coding, le predictive coding et le cerveau bayésien sont des cas particuliers (voir VI.2).

**Pourquoi ce principe engendre chaque phénomène** (chaîne déductive, [SUGGÉRÉ] sauf mention) :

| Phénomène | Conséquence de l'objectif prédictif contraint |
|-----------|-----------------------------------------------|
| **Haute dimension / mixed selectivity** | Pour qu'un lecteur **linéaire** (les readouts corticaux, et chez TRIBE le readout BOLD) puisse extraire des fonctions arbitraires du futur, la représentation doit être *expressive* → conjonctions non linéaires, dimension élevée (séparabilité). [DÉMONTRÉ en théorie : Rigotti/Fusi] |
| **Codage distribué** | Étaler l'information sur de nombreuses unités maximise la capacité sous bruit (un code local sature) → distribution. |
| **Neural manifolds (basse dim intrinsèque)** | Le **futur prédictible** du monde est de basse dimension intrinsèque (structure latente) ; la représentation utile y est donc confinée → manifold. La tension « basse dim manifold ↔ spectre haute dim » se résout : **rang effectif élevé** (beaucoup de directions lisibles) **mais** géométrie repliée sur une variété de faible dimension intrinsèque — c'est exactement la *manifold capacity* (Chung & Sompolinsky). |
| **Géométrie de l'abstraction (CCGP)** | Pour **généraliser** la prédiction à des combinaisons jamais vues (un objectif prédictif vorace en données), il faut **factoriser** les variables latentes → format abstrait/parallèle (CCGP élevé). [DÉMONTRÉ en réseaux : Bernardi, Sorscher, Flesch] |
| **Compositionnalité** | Si le monde est génératif/compositionnel, la factorisation la plus *efficace* (au sens du bottleneck) réutilise des directions primitives → arithmétique vectorielle. |
| **Intégration multimodale** | Un **objectif prédictif unique** sur plusieurs flux force un **latent partagé** (les modalités se prédisent mutuellement) → sous-espaces partagés + pondération par fiabilité (= la facette bayésienne). |
| **Hiérarchie** | Prédire à de **multiples échelles** spatio-temporelles est résolu par une **profondeur** de traitement (composition de prédictions) → hiérarchie. |
| **Fenêtres temporelles** | L'**horizon prédictif** croît avec la profondeur (prédire loin nécessite d'intégrer loin) → fenêtres temporelles croissantes le long du gradient. [SUGGÉRÉ : Hasson, Honey ; lien Successor Representations] |

**Le compromis expressivité ↔ abstraction (la question fondamentale de l'Étape 4) est donc la *signature géométrique* de cet optimum** : expressivité = condition de lisibilité (Marr 2 du « prédire n'importe quoi »), abstraction = condition de généralisation (Marr 2 du « prédire le nouveau »). Les deux sont les **coordonnées couplées d'une même frontière de Pareto**, pas deux objectifs indépendants. C'est le cœur conceptuel du dossier.

**Antériorité & ancrage.** Bialek & Palmer (information prédictive optimale dans la rétine) ; Tishby (information bottleneck) ; Chung & Sompolinsky (manifold capacity unifiant dimension et classification) ; Sorscher et al. 2022 (géométrie/few-shot reliant abstraction et dimension) ; Richards et al. 2019 (cadre objectif/architecture/règle d'apprentissage). Aucun n'a *cartographié* ce compromis sur le cortex humain entier en naturaliste multimodal — d'où la nouveauté du programme.

## VI.2 — Concurrentes, ou différents niveaux du même phénomène ? (Q2)

**Thèse.** La plupart des « rivalités » sont un **artefact de catégorie** : les théories vivent à des **niveaux d'analyse différents** (Marr 1976 ; décomposition objectif/architecture/règle de Richards et al. 2019). Elles ne se contredisent que rarement *au sein* d'un même niveau.

| Niveau (Marr / Richards) | Question | Théories | Relation |
|--------------------------|----------|----------|----------|
| **1 — Computationnel / Objectif** (*pourquoi*) | Qu'optimise le cortex ? | Efficient, Predictive, Bayesian, Active Inference, Successor/Predictive Rep. | **Emboîtées, pas rivales** : efficient = max info/coût ; predictive = max info *prédictive* ; bayesian = représenter le postérieur ; active inference = + action ; successor = horizon temporel. Cas particuliers d'un même principe variationnel (énergie libre / bottleneck prédictif). |
| **2 — Représentationnel / Format** (*quoi*) | Quelle géométrie ? | High-dim, Mixed selectivity, Abstraction, Manifolds, Sparse/distribué, Compositional | **Mesures différentes d'une même géométrie** : spectre, CCGP, dim intrinsèque, parcimonie ne sont pas des théories rivales mais des *coordonnées* de l'espace géométrique. |
| **3 — Implémentation / Architecture** (*comment*) | Par où circule l'info ? | Hiérarchie, Communication subspaces, Global Workspace | Décrivent le substrat et le routage. |

**Les rares concurrences *réelles* (intra-niveau), donc les expériences décisives à mener :**
- **Niveau 2** : *sparse/local* vs *distribué/dense* (statistique d'activité) ; *manifold basse dim* vs *spectre haute dim* (réconcilié par manifold-capacity, mais l'exposant exact reste un test) ; *abstraction* vs *mixed selectivity pur* — **vraie tension testable** : un code purement aléatoirement mixte a CCGP ≈ chance, un code abstrait a CCGP élevé ; le résultat de Bernardi (les deux coexistent) est *non trivial* et c'est précisément ce que le programme cartographie.
- **Niveau 3** : *Global Workspace* (intégration centralisée par un hub, ignition non linéaire) vs *Communication subspaces* (routage distribué pair-à-pair) — **architectures concurrentes** de l'intégration.
- **Niveau 1** : *efficient* (décorréler le présent) vs *predictive* (préserver l'info sur le futur) font des prédictions **opposées** sur la réponse aux stimuli prévisibles (amplification vs suppression) — discriminable (VI.4).

**Conclusion Q2.** Concurrence *globale* : non. Complémentarité **inter-niveaux** (un objectif → une géométrie → une architecture) : oui. Concurrences *locales* précises : oui, et ce sont elles qui définissent les expériences cruciales.

## VI.3 — Cadre théorique unifié proposé (Q3)

**« Hypothèse de Géométrie Prédictive » (HGP)** — trois couches articulées par une chaîne causale, organisées le long du gradient cortical :

```
                         OBJECTIF (niveau 1, "pourquoi")
   minimiser l'énergie libre prédictive multimodale sous contrainte de ressources
   = max I(repr ; futur multimodal) - β·I(entrée ; repr)
                                   │
                                   ▼  (l'optimum se réalise comme…)
                         GÉOMÉTRIE (niveau 2, "quoi")
   un compromis expressivité (dim, mixed selectivity, SD)
            ↔ abstraction (CCGP, factorisation, compositionnalité)
   sur une variété de faible dimension intrinsèque mais de rang effectif élevé
                                   │
                                   ▼  (réalisé par…)
                       ARCHITECTURE (niveau 3, "comment")
   hiérarchie (profondeur = échelles) + fusion multimodale pondérée par fiabilité
            + communication par sous-espaces (routage)
                                   │
                                   ▼  (organisé selon…)
            L'AXE ORGANISATEUR : le gradient cortical principal (Margulies)
   unimodal → transmodal ⇔ horizon prédictif court → long, expressivité → abstraction
```

**Énoncés du cadre HGP (falsifiables) :**
- **(HGP-1)** Position sur le gradient ⇔ position sur la frontière de Pareto expressivité/abstraction : le transmodal privilégie l'abstraction (CCGP↑) et l'horizon long ; l'unimodal privilégie l'expressivité locale et l'horizon court.
- **(HGP-2)** L'intégration multimodale est la *force motrice* qui pousse vers l'abstraction (prédire plusieurs flux force un latent partagé factorisé).
- **(HGP-3)** Les facettes normatives (efficient/predictive/bayesian) ne sont pas à choisir : elles indexent *où sur le gradient* et *sur quelle modalité* domine telle contrainte (efficient en sensoriel précoce ; predictive/bayesian en associatif).

Ce cadre **n'invente pas** une théorie de plus : il **ordonne** les 15 théories comme facettes d'un optimum unique, et fait du **gradient** l'axe le long duquel les facettes se relaient. C'est la contribution conceptuelle revendiquée par le programme.

## VI.4 — Prédictions uniques discriminantes, théorie par théorie (Q4)

Pour *distinguer expérimentalement* chaque théorie des autres, il faut sa signature **que les autres ne prédisent pas**. Table des expériences décisives :

| Théorie | **Prédiction UNIQUE** (discriminante) | Expérience décisive |
|---------|---------------------------------------|---------------------|
| Efficient Coding | Le code **se ré-blanchit** quand on change les **statistiques d'entrée** (adaptation à la redondance présente) | Manipuler les statistiques du stimulus → mesurer décorrélation/whitening |
| Predictive Coding | Réponse **décroît avec la prévisibilité** (suppression d'attente) + unités d'erreur ; *opposé* d'efficient sur stimulus prévisible | Manipuler la prévisibilité (pas seulement la fréquence) → expectation suppression graduée |
| Bayesian Brain | Représentation explicite de l'**incertitude** ; poids inter-indices **∝ fiabilité** | Dégrader la fiabilité d'un indice → décoder l'incertitude + réallocation optimale des poids |
| Active Inference | **Action** sélectionnée pour minimiser l'énergie libre attendue (exploration épistémique) | Boucle fermée perception-action ; **impossible sans agent** |
| Successor / Predictive Rep. | Décodage des **états futurs** à un horizon actualisé ; distorsions type champs de lieu prédictifs ; **gradient d'horizon** | Décoder l'occupation future ; mesurer l'horizon le long de la hiérarchie |
| High-dim coding | **Exposant de loi de puissance** du spectre lié à la dim du stimulus (≈1, Stringer) | Mesurer α vs dimension du manifold de stimulus |
| Mixed Selectivity | **Variance d'interaction** non nulle ; SD élevée ; effondrement en essais erronés | ANOVA factorielle (NMSI) ; SD ; corrélation dim ↔ performance |
| Abstraction geometry | **CCGP élevé + géométrie en parallélogramme** ; *mixed selectivity pur prédit CCGP ≈ chance* → **la paire (CCGP haut, SD haute) est la signature unique** | CCGP + SD conjoints (réplication Bernardi à l'échelle corticale) |
| Neural manifolds | **Dim intrinsèque ≪ ambiante** + **alignabilité** inter-sujets/sessions par rotation | TwoNN + Procrustes inter-sujets |
| Sparse vs distributed | **Kurtosis** (parcimonie vie/population) ; nb d'unités/concept ; robustesse à l'ablation | Histogramme d'activité ; courbe ablation aléatoire |
| Compositional | **Réutilisation de directions** entre concepts (vecteurs de différence parallèles) ; additivité | Tests d'analogie vectorielle ; angles principaux entre directions concept |
| Hierarchy | **Monotonie** complexité/échelle/RF + correspondance couche↔aire | Gradient monotone des métriques le long couches/cortex |
| Communication subspaces | Sous-espace **inter-aires prédictif orthogonal** au sous-espace de plus grande variance locale | Régression sous-espace + angles principaux (rang réduit, non aligné) |
| Global Workspace | **Ignition non linéaire** (broadcast tout-ou-rien) ; contenu globalement décodable *seulement après* le seuil | Manipulation attention/conscience (masquage, clignement attentionnel) ; bifurcation |

**Lecture clé.** Deux signatures sont *mutuellement exclusives* et donc les plus informatives : (i) efficient (suppression non) vs predictive (suppression oui) sur stimulus prévisible ; (ii) mixed selectivity pur (CCGP bas) vs abstraction (CCGP haut) à SD égale. Ce sont les pivots expérimentaux.

## VI.5 — Ce que TRIBE peut réellement tester, et ce qui exige d'autres modèles/données (Q5)

| Prédiction unique | Testable dans **TRIBE** ? | Sinon, **quel modèle/donnée** ? |
|-------------------|---------------------------|---------------------------------|
| High-dim / loi de puissance | **Oui** (P_fus par couche, P_bold) | — |
| Mixed selectivity (NMSI, SD) | **Oui** (P_fus) | — |
| **Abstraction (CCGP+SD)** | **Oui — pilier** ; émergence via P_fus vs P_enc, OOD | validation : ECoG/7T humain |
| Manifolds (dim intrinsèque, alignabilité) | **Oui** (P_fus ; alignabilité via readouts par sujet) | — |
| Sparse/distribué | **Oui** (P_fus par couche/modalité) | — |
| Compositionnalité | **Partiel** (risque héritage P_enc → bien séparer) | modèles à latent contrôlé |
| Hiérarchie / gradient | **Oui** (couches P_fus ; gradient P_bold) | — |
| Communication subspaces | **Oui** (inter-couches, → parcelles) | (cortex : connectivité dirigée, ECoG) |
| **Intégration multimodale / fiabilité (Bayesian)** | **Oui partiel** : dégrader le SNR d'une modalité → réallocation des poids ; mais **TRIBE ne sort qu'un point**, pas une distribution | **MindEye / modèles génératifs** (sortie distributionnelle) pour l'incertitude explicite |
| Contenu prédictif / horizon (Successor) | **Partiel** : film naturaliste ≠ espace d'états propre ; horizon mesurable mais bruité | **Neuroformer / fMRI-LM** (dynamique d'états cérébraux) ; tâches de navigation |
| Predictive coding *architecture* (erreur vs prédiction, laminaire) | **Non** : seul le *contenu* prédictif, pas le mécanisme à unités d'erreur | **PredNet / réseaux Rao-Ballard** ; enregistrements **laminaires** (pas le BOLD) |
| Efficient coding (ré-blanchiment selon stats d'entrée) | **Partiel** : nécessite ré-entraînement sur stats variées | données/modèles avec stats de stimulus contrôlées |
| **Bayesian — code distributionnel complet** | **Non** : readout déterministe | modèles à sorties probabilistes |
| **Active Inference** | **Non** : TRIBE est passif, pas de boucle action | **agents/world-models** (Dreamer, RL incarné) + comportement |
| **Global Workspace — ignition/conscience** | **Non** : pas d'état attentionnel ni de seuil | modèles à goulot attentionnel récurrent ; paradigmes de conscience (masquage, anesthésie, MEG/EEG) |
| Validation **causale biologique** (toute théorie) | **Non** (E3) : TRIBE ne démontre que sur lui-même | **ECoG, 7T, MEG, TMS, calcium imaging** |

**Synthèse.** TRIBE est un instrument **quasi-complet pour le niveau 2 (géométrie)** et **partiel pour le niveau 1 (objectif), via le ré-entraînement de variantes d'objectif** (Étude 3). Il est **aveugle** à : l'action (active inference), la conscience/ignition (global workspace), le code distributionnel complet, et le *mécanisme* biophysique du predictive coding. **Ces angles morts sont précisément la justification d'une plateforme multi-backend** (VI.6) : chaque famille théorique réclame un type de modèle différent ; une plateforme qui n'accueille que TRIBE ne pourra jamais trancher le niveau 1.

## VI.6 — La nouvelle question fondamentale qui émerge

La réflexion ci-dessus déplace la question. Jusqu'ici : *« le cortex optimise-t-il un compromis expressivité/abstraction ? »* (une hypothèse à vérifier). Mais si **un objectif engendre une géométrie** (VI.1) et si **différents modèles instancient différents objectifs** (VI.5), alors on peut poser le **problème inverse** :

> **NOUVELLE QUESTION — Neurosciences normatives inverses.**
> *La géométrie des représentations corticales permet-elle d'**identifier**, de façon unique, l'objectif et les contraintes que le cortex optimise ? Autrement dit : en balayant une famille de modèles d'encodage entraînés sous des objectifs différents (prédictif/multimodal, contrastif, génératif, agentique…), peut-on inverser l'application « objectif → géométrie » et lire, dans la géométrie corticale mesurée, quel objectif + quelles contraintes la produisent — et le long du gradient, comment cet objectif effectif varie ?*

Pourquoi c'est plus fort que la question précédente :
1. **Elle retourne la logique de l'encodage.** Au lieu de demander « tel modèle prédit-il le cerveau ? » (corrélationnel, saturé), elle demande « quelle **classe d'objectifs** est compatible avec la géométrie corticale ? » — une question d'**identifiabilité** normative.
2. **Elle exige nativement le multi-backend.** Chaque backend (TRIBE = prédictif multimodal ; MindEye = génératif/reconstruction ; Neuroformer/fMRI-LM = dynamique ; un world-model = agentique) est un **échantillon de l'espace des objectifs**. La plateforme `tribe_interp` devient l'instrument qui **balaye cet espace** et teste l'identifiabilité — ce qui justifie l'architecture générique demandée (cf. `docs/notes/architecture_generique.md`).
3. **Elle est falsifiable et a un enjeu de fond.** Si des objectifs très différents produisent la *même* géométrie corticale (non-identifiabilité), alors « le cerveau optimise X » est **sous-déterminé par les données d'encodage** — résultat négatif majeur (limite épistémique du programme brain-encoding, dans la lignée des critiques de Conwell, Prince, Kell). Si au contraire la géométrie **contraint fortement** l'objectif, on obtient une **caractérisation normative du cortex** par inversion — résultat positif majeur.
4. **Elle subsume le compromis expressivité/abstraction** comme *coordonnée* de l'espace géométrique à inverser, et le **gradient** comme la trajectoire de l'objectif effectif le long du cortex.

**Programme révisé (intégration).** Les Études 1–5 (Partie V) restent le **socle empirique** (établir et cartographier la géométrie). La nouvelle question ajoute une **Étude 6 — Identifiabilité normative inverse** : entraîner ≥3 backends sous objectifs distincts, mesurer leurs géométries (mêmes métriques), et tester si la géométrie corticale discrimine les objectifs (classification/régression objectif→géométrie + bornes d'identifiabilité). Cible : **NeurIPS/ICLR** (méthode) puis **Nature Neuroscience/PNAS** (implication neuro). C'est la contribution la plus originale et la plus risquée — donc la plus publiable si elle aboutit.

---

## Conclusion

Les 15 théories ne se valent pas comme cibles pour TRIBE. **Active inference et le volet conscience du Global Workspace sont hors de portée** (système passif). Les théories **normatives** fournissent le *pourquoi* mais sont peu discriminables seules dans un encodeur. Les théories de **format géométrique** sont, elles, **directement et non-circulairement testables**, et convergent toutes vers un unique compromis — **expressivité vs abstraction** — dont la **carte hiérarchique en naturaliste multimodal n'existe pas encore pour le cortex humain**. C'est la question fondamentale du programme : non pas « interpréter TRIBE », mais utiliser TRIBE comme le seul instrument capable de produire, dans la même monnaie que l'électrophysiologie (CCGP/SD), une **prédiction cartographique testable** du principe géométrique qui organise le cortex.
