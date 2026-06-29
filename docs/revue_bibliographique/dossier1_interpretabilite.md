# Dossier de recherche — Interprétabilité mécaniste de TRIBE et potentiel de publication en neurosciences computationnelles

*Préparé le 2026-06-29. Document de cadrage scientifique, sans implémentation. Objectif : identifier une véritable question scientifique, en évaluer la nouveauté, puis concevoir des expériences falsifiables.*

---

## 0. Résumé exécutif

**Verdict global.** Les six pistes proposées sont inégales. Trois sont en grande partie *déjà traitées* dans la littérature (TRW langagières, émergence sémantique par probes, routage linéaire) ; deux sont **trendy mais piégées** par l'architecture réelle de TRIBE (SAE, « directions = aires ») ; une seule — les **circuits multimodaux causaux** (piste 4) — combine faisabilité, nouveauté et pertinence neuro. La piste 5 (conditionnement par sujet) est un second sujet propre et original mais étroit (4 sujets).

**Le point critique central** (à internaliser avant tout) : *TRIBE n'est pas un modèle du cerveau, c'est une tête de fusion peu profonde (Transformer 8 couches, d=1024) posée sur des encodeurs de fondation **gelés** (Llama-3.2-3B, Wav2Vec-BERT-2.0, V-JEPA 2).* La quasi-totalité du contenu représentationnel riche vit dans les modèles gelés ; le Transformer n'apprend que la **fusion + l'intégration temporelle + la projection vers le BOLD**. Toute « interprétabilité de TRIBE » doit expliciter *de quel objet* on parle (la tête, ou les features de fondation vues à travers la tête), sous peine de redécouvrir des résultats connus sur les modèles de fondation en croyant étudier le cerveau.

**Le piège épistémique majeur** : un modèle d'encodage est *entraîné à refitter le BOLD*. Interpréter ses entrailles renseigne d'abord sur **le modèle**, pas sur le cerveau. Une contribution neuroscientifique réelle exige que le modèle **génère une prédiction nouvelle, falsifiable et vérifiable contre des données neuronales indépendantes** (autre dataset, lésions, intracrânien, anatomie connue). Sinon l'analyse est circulaire.

**Recommandation.** Construire **un projet phare** (`Étude A`) et **un projet satellite** (`Étude B`) :

- **Étude A — « Où et comment le cortex lie-t-il les modalités ? Cartographie *causale* de l'intégration multimodale via TRIBE. »** Fusion de la piste 4 (causalité : activation patching / resample ablation sur les jetons de modalité et les têtes d'attention) avec un ancrage neuro fort : tester si la **nécessité causale de l'intégration** prédite par le modèle (i) se concentre dans les cortex associatifs et le STS comme attendu, (ii) **récapitule le gradient principal cortical unimodal→transmodal** (Margulies et al. 2016) et la hiérarchie de Mesulam, (iii) **se valide sur un dataset indépendant** et contre la littérature multisensorielle. Cela *transforme en résultat causal* ce que le papier TRIBE ne montre que de façon corrélationnelle (leurs Fig. 4–5).

- **Étude B — « La variabilité inter-individuelle corticale est-elle de basse dimension, et où agit-elle dans le calcul ? »** Piste 5 : disséquer le *subject embedding* (vecteur appris, injecté en entrée du Transformer) — agit-il seulement en lecture finale ou module-t-il les représentations internes ? Lien direct avec l'hyperalignement (Haxby 2011) et le Shared Response Model (Chen 2015).

Les sections 6–8 détaillent protocoles, métriques, contrôles, plan d'article et revues cibles.

---

## 1. Ce qu'est réellement TRIBE — et pourquoi l'architecture conditionne tout

Source : d'Ascoli, Rapin, Benchetrit, Banville, King (Meta AI), *TRIBE: TRImodal Brain Encoder for whole-brain fMRI response prediction*, arXiv:2507.22229 (2025) ; code : `github.com/facebookresearch/algonauts-2025`. Vainqueur du concours **Algonauts 2025** (1ᵉ/263).

### 1.1 Pipeline exact

1. **Cible.** Régression du signal BOLD à chaque TR (**TR = 1,49 s**) sur **1 000 parcelles** de l'atlas **Schaefer-1000**, espace MNI152NLin2009cAsym, z-scoré par parcelle et par session. Dataset **Courtois NeuroMod (CNeuroMod)** : participants regardant *Friends* (saisons 1–6) + 4 films ; >80 h de fMRI/sujet ; **4 sujets** retenus pour Algonauts 2025.
2. **Features gelées (jamais fine-tunées) :**
   - **Texte** : transcriptions horodatées → pour chaque mot, contexte de **k=1024 mots** précédents → **Llama-3.2-3B** ; embeddings par couche, moyennés sur les tokens du mot, D_text=2048 ; ré-échantillonnés sur une grille **2 Hz**.
   - **Audio** : **Wav2Vec-BERT-2.0**, chunks de 60 s, hidden states ré-échantillonnés 50 Hz → **2 Hz**, D_audio=1024. *Note : bidirectionnel (passé + futur de la fenêtre).*
   - **Vidéo** : **V-JEPA 2 (giant)**, 64 frames sur les 4 s précédentes par bin, moyenne sur les patch tokens (⇒ **perte de l'information spatiale/rétinotopique**, limite assumée), D_video=1280, à 2 Hz.
3. **Fusion.** Pour chaque modalité, les couches sont regroupées en **L groupes** moyennés → [L, D_m], concaténés, projetés par une couche linéaire vers **D=1024** + LayerNorm. Concaténation des 3 modalités ⇒ séquence de jetons multimodaux **3 × 1024**.
4. **Transformer encodeur.** Fenêtres T = N·TR ; **embeddings positionnels appris** + **embedding de sujet appris** ; **8 couches, 8 têtes**. Pooling adaptatif (fT → N) ⇒ un vecteur par TR. **Couche linéaire conditionnée par sujet** → 1 000 parcelles (cf. Défossez 2023).
5. **Entraînement.** *Modality dropout* (masquage aléatoire d'une/deux modalités) ; AdamW ; SWA ; **ensemble de 1 000 modèles** pondérés par parcelle (softmax T=0,3) pour la compétition.

### 1.2 Résultats saillants (utiles comme points d'ancrage falsifiables)

- Score d'encodage (Pearson moyen) **0,2146** OOD / **0,3195** in-distribution (*Friends* S7) ; **54 % de variance explicable** en moyenne (corrélation normalisée par le plafond de bruit) ; quasi-plafond en cortex auditif/langagier.
- **Multimodalité** : unimodaux ≈ 0,22 (texte) / 0,24 (audio) / 0,25 (vidéo) ; bimodal texte+vidéo 0,30 ; trimodal 0,31. Le gain multimodal est **maximal en cortex associatif** (préfrontal, parieto-occipito-temporal, +30 %) et **négatif en V1** (la vidéo seule y fait mieux).
- **Cartes corrélationnelles** : audio domine le gyrus temporal, vidéo l'occipital/pariétal, texte le pariétal/préfrontal (sémantique) ; interactions bimodales texte+audio (STS supérieur), vidéo+audio (cortex visuel ventral/dorsal).
- **Ablations** : multi-sujet 0,31 → 0,29 (mono-sujet) ; **sans Transformer 0,31 → 0,23** (la non-linéarité/fusion compte beaucoup) ; scaling non saturé avec les données et avec le contexte LLM (jusqu'à 1024 mots).

### 1.3 Conséquences directes pour l'interprétabilité (lire avant les pistes)

- **(C1) Le « cerveau computationnel » de TRIBE est mince.** 8 couches, d=1024, et surtout **seulement 3 jetons de modalité par pas de temps**. « L'intégration multimodale » dans la tête = attention entre 3 jetons (× temps). C'est *un avantage* (modèle minuscule, patching trivialement faisable, espace de circuits petit) mais *une limite* (peu de « circuits » riches à la GPT-2-IOI ; risque de sur-interprétation).
- **(C2) Les fenêtres temporelles longues sont en grande partie héritées des encodeurs gelés** (Llama 1024 mots ; Wav2Vec-BERT 60 s ; V-JEPA 4 s), pas calculées par la tête. ⇒ La piste 1 telle quelle confond deux sources de TRW.
- **(C3) Le contenu sémantique riche vit dans les features gelées.** Probes (piste 2) et SAE (piste 3) sur la *tête* renseignent surtout sur la fusion ; sur les *features gelées*, on étudie en réalité Llama/V-JEPA/W2V-BERT (champ déjà très peuplé).
- **(C4) La lecture finale est linéaire et conditionnée par sujet.** « Quelle direction du résiduel pilote quelle parcelle » (piste 6) est en grande partie *lisible dans la matrice de readout* ⇒ peu profond mécaniquement.
- **(C5) Spatialité visuelle détruite** (moyenne des patch tokens) ⇒ toute question rétinotopique/spatiale est hors de portée sans ré-extraction des features.
- **(C6) L'objet « analysable » n'est pas l'ensemble de 1 000 modèles** (artefact de compétition) **mais un modèle unique** réentraîné proprement, idéalement *sans SWA/ensemble* pour la reproductibilité des analyses causales.

---

## 2. Grille d'évaluation des pistes

Chaque piste est notée sur 5 axes (1–5) :

| Axe | Question |
|---|---|
| **Nouveauté** | Quelqu'un l'a-t-il déjà fait (surtout hors multimodal) ? |
| **Pertinence neuro** | Apporte-t-elle une connaissance *sur le cerveau*, pas seulement sur le modèle ? |
| **Falsifiabilité** | Hypothèses réfutables avec contrôles clairs ? |
| **Faisabilité** | Réaliste avec TRIBE public + CNeuroMod + 1 GPU ? |
| **Risque de circularité / sur-interprétation** | (inversé : 5 = faible risque) |

---

## 3. Évaluation critique des six pistes

### Piste 1 — Fenêtres réceptives temporelles (TRW)

**Idée.** Quelles couches/têtes représentent quelles échelles temporelles ; l'ablation dégrade-t-elle préférentiellement les régions à longue fenêtre (DMN, préfrontal) ? Comparaison Hasson/Honey/Nastase.

**Littérature & antériorité.**
- *Neuro* : Hasson et al. 2008 (*J. Neurosci.*, « hierarchy of temporal receptive windows ») ; Lerner et al. 2011 (scrambling mot/phrase/paragraphe) ; Honey et al. 2012 (*Neuron*, accumulation lente) ; Chien & Honey 2020 ; Baldassano et al. 2017 (event segmentation). Gradient TRW court (sensoriel) → long (transmodal) **déjà bien établi**.
- *Modèle→cerveau* : **Jain & Huth 2018 (NeurIPS), « Incorporating context into language models reveals a cortical hierarchy of temporal receptive fields »** — c'est *quasiment cette piste*, faite avec un LSTM : la longueur de contexte mappe une hiérarchie corticale de TRW. Toneva & Wehbe 2019. **Chung et al. 2023 (arXiv:2310.07106)** : la structure temporelle du langage cortical correspond à la hiérarchie en couches des LLMs. Et **TRIBE lui-même (Fig. 6c)** montre déjà que l'allongement du contexte LLM améliore l'encodage sans plateau.

**Nouveauté.** Faible→moyenne. Le cœur (contexte → hiérarchie TRW) est *déjà publié*. **Confond C2** : les TRW « de TRIBE » sont surtout celles des encodeurs gelés.

**Reframing possible (ce qui pourrait sauver la piste).** TRW **cross-modales** : la longueur d'intégration temporelle *diffère-t-elle selon la modalité* pour une même parcelle, et la tête de fusion crée-t-elle des TRW *émergentes* absentes des encodeurs unimodaux ? Manipulation propre : faire varier *indépendamment* le contexte de chaque encodeur (1024 vs 64 vs 4 mots ; 60 s vs 4 s audio ; 16 s vs 4 s vidéo) **et** la fenêtre T du Transformer, puis décomposer la variance par parcelle. C'est la seule version non triviale.

**Hypothèses falsifiables.** H1 : la fenêtre T de la *tête* a un effet marginal sur les parcelles transmodales une fois le contexte des encodeurs fixé (⇒ TRW essentiellement héritées). H1-alt : il existe des parcelles dont l'encodage ne s'améliore qu'en allongeant *conjointement* T et le contexte (TRW émergente de fusion).

**Risques.** Circularité C2 ; difficile de distinguer TRW « du modèle » de TRW « du cerveau » ; recouvrement fort avec Jain & Huth.

**Scores** — Nouveauté 2 · Neuro 3 · Falsifiabilité 4 · Faisabilité 4 · Anti-circularité 2. **Verdict : à écarter en standalone ; éventuellement un *paragraphe* de l'Étude A.**

---

### Piste 2 — Émergence des représentations sémantiques (probes par couche)

**Idée.** Probes linéaires par couche pour concepts (visage, parole, mouvement, lieux, émotions, interactions sociales…), localiser leur apparition, stabilité, contribution au BOLD.

**Littérature & antériorité.** « BERTology » et probing (Tenney 2019, Hewitt & Manning 2019) ; côté cerveau : Brain-Score (Schrimpf et al. 2018/2020), Caucheteux & King 2022 (*Comms Biol*), Antonello et al. 2023/2024 (arXiv:2305.11863, scaling laws encoding), Huth et al. 2016 (atlas sémantique), Popham et al. 2021. Probing par couche × alignement cérébral = **champ saturé**.

**Nouveauté.** Faible en standalone. **Confond C3** : sonder *où* un concept « émerge » dans Llama/V-JEPA n'est pas une découverte sur le cerveau. Sonder la *tête* (8 couches) est peu informatif (entrées déjà high-level).

**Ce qui resterait pertinent.** Non pas « où le concept émerge » mais « **le concept est-il porté de façon causale par la même sous-représentation que celle qui pilote l'aire corticale attendue** ? » (p. ex. probe « visage » ↔ FFA). Cela rejoint la piste 4/6 (causalité) et devient intéressant ; seul, c'est descriptif.

**Hypothèses falsifiables.** H : la direction probe-« parole » est causalement nécessaire à l'encodage des parcelles auditives/STS mais pas de V1 (test par ablation de la direction, cf. §6). Réfutation : ablation sans effet régional spécifique.

**Risques.** Descriptif (« voici une représentation ici »), exactement ce que l'utilisatrice veut éviter ; annotation des concepts coûteuse et bruitée sur des films.

**Scores** — Nouveauté 2 · Neuro 2 · Falsifiabilité 3 · Faisabilité 3 · Anti-circularité 2. **Verdict : écartée en standalone ; fournit les *sondes* (probes) utilisées comme outils dans l'Étude A.**

---

### Piste 3 — Sparse Autoencoders (SAE) sur les activations internes

**Idée.** Entraîner un SAE, découvrir des features interprétables, visualiser, déterminer quelles régions corticales elles influencent, chercher des features multimodales.

**Littérature & antériorité.** SAE/dictionary learning : Cunningham et al. 2023, Bricken et al. 2023, Templeton et al. 2024 (*Scaling Monosemanticity*), Gao et al. 2024 (OpenAI), Lieberum et al. 2024 (*Gemma Scope*), Marks et al. 2024 (*sparse feature circuits*). Vision/vidéo : *Prisma* (arXiv:2504.19475). **Et surtout, antécédent direct : *Interpreting Brain Responses to Language with Sparse Features from Language Models* (arXiv:2606.06857, 2026)** — SAE-features de LM pour interpréter les réponses cérébrales (unimodal langage). ⇒ L'idée « SAE → features → cerveau » **existe déjà** côté langage.

**Nouveauté.** Moyenne, **conditionnelle** : l'angle *multimodal* (features qui ne s'allument que sur des co-occurrences audio-visuelles, p. ex. « quelqu'un parle à l'écran ») n'a pas été fait à ma connaissance. Mais :

**Problème de fond (C1/C3).** *Où* entraîner le SAE ?
- *Sur la tête* (résiduel du Transformer 8 couches, d=1024, 3 jetons) : trop peu de capacité/diversité ⇒ dictionnaire pauvre, features peu monosémantiques. Mauvais ROI.
- *Sur les features gelées* (Llama/V-JEPA/W2V-BERT) : alors **on interprète les modèles de fondation, pas TRIBE ni le cerveau** ⇒ proche de l'antécédent 2606.06857, faible nouveauté.

**Hypothèses falsifiables.** H : il existe des features SAE *multimodales* (réponse non-additive à audio∧vidéo) dont l'ablation dégrade sélectivement l'encodage du STS/cortex associatif. Réfutation : toutes les features utiles sont unimodales ou leur ablation est spatialement non spécifique.

**Risques.** (i) Coût/instabilité (choix d'expansion, sparsité, dead features, évaluation de l'interprétabilité notoirement subjective) ; (ii) **risque de sur-interprétation maximal** (« features interprétables » ↛ « features causales pour le cerveau ») ; (iii) la valeur neuro dépend entièrement de la validation causale, pas du SAE lui-même.

**Scores** — Nouveauté 3 · Neuro 2,5 · Falsifiabilité 3 · Faisabilité 2 · Anti-circularité 2. **Verdict : haute visibilité « hype » mais risque/coût élevés et nouveauté entamée par 2606.06857. À garder comme *extension* exploratoire de l'Étude A (features multimodales causales), pas comme socle.**

---

### Piste 4 — Circuits multimodaux (activation patching, resample ablation, causal tracing) ⭐

**Idée.** Comprendre causalement comment visuel/auditif/textuel interagissent ; circuits spécialisés vs intégration distribuée ; composants causaux pour certaines régions.

**Littérature & antériorité.** Méthodes mech-interp : Elhage et al. 2021 (framework) ; Olsson 2022 (induction heads) ; Meng et al. 2022 (ROME/causal tracing) ; Wang et al. 2022 (IOI) ; Geiger et al. (causal abstraction) ; Heimersheim & Nanda 2024 (arXiv:2404.15255, *How to use and interpret activation patching*). **Aucune** application de patching/causal tracing à un **encodeur cérébral trimodal** à ma connaissance. Côté multisensoriel neuro : Beauchamp 2004, Calvert 2001, GHazanfar & Schroeder 2006 (STS comme hub), Stein & Stanford 2008. TRIBE n'en donne qu'une vue **corrélationnelle** (masquage de modalités, Fig. 4–5).

**Nouveauté.** **Élevée.** Transformer la corrélation (« le multimodal aide en cortex associatif ») en **affirmation causale et localisée** : *quels composants* (jetons de modalité, têtes, positions) sont *causalement nécessaires* à la prédiction de *quelles parcelles*, et la **nécessité de l'interaction** (vs simple addition unimodale) se concentre-t-elle dans les hubs multisensoriels attendus ?

**Pertinence neuro.** Forte *si* validée hors modèle : le modèle génère une carte de « nécessité d'intégration » → prédiction falsifiable sur la localisation de l'intégration multisensorielle, confrontable au STS, au gradient de Margulies, à la hiérarchie de Mesulam, et à un **dataset indépendant**.

**Hypothèses falsifiables.**
- **H4.1** L'effet causal du *terme d'interaction* (patching croisé entre jetons de modalité) est significativement plus grand dans les parcelles associatives/STS que sensorielles primaires.
- **H4.2** La carte de nécessité causale **n'est pas** une simple somme des cartes unimodales (super-additivité localisée) — sinon « intégration » = artefact.
- **H4.3** Le rang de la parcelle sur le **gradient principal** (Margulies 2016) prédit l'amplitude de l'effet d'interaction (corrélation positive).
- **H4.4** La carte se réplique entre sujets et **sur un dataset/film indépendant**.

**Risques.** (i) Faible profondeur (8 couches) ⇒ « circuit » peu spectaculaire — mais la question causale reste valide ; (ii) attention sur 3 jetons ⇒ veiller à ne pas sur-vendre des « circuits » ; (iii) **circularité** si validation seulement intra-modèle — d'où H4.4 obligatoire ; (iv) le patching modifie une distribution apprise, pas le cerveau : formuler les claims comme « le modèle implique que… » + validation externe.

**Faisabilité.** Excellente : modèle minuscule, code public, hooks triviaux (nnsight/TransformerLens-like), CNeuroMod a des films vus deux fois (plafond de bruit) et des films OOD.

**Scores** — Nouveauté 4,5 · Neuro 4 · Falsifiabilité 5 · Faisabilité 5 · Anti-circularité 3,5 (4 avec H4.4). **Verdict : SOCLE de l'Étude A.**

---

### Piste 5 — Variabilité inter-sujets / conditionnement par sujet ⭐ (satellite)

**Idée.** Le subject embedding agit-il comme simple ajustement final, ou modifie-t-il les représentations internes ? Quelles couches ?

**Littérature & antériorité.** Hyperalignement (Haxby et al. 2011, *Neuron*) ; Shared Response Model (Chen et al. 2015, NeurIPS ; *fast SRM* arXiv:1909.12537) ; *A shared neural encoding model…* (arXiv:2006.15802) ; individual differences en connectivité (Finn et al. 2015, « connectome fingerprinting ») ; Défossez et al. 2023 (couche conditionnée par sujet, dont TRIBE s'inspire). La *question mécaniste précise* — « le vecteur sujet est-il un biais de lecture de bas rang ou réoriente-t-il le calcul interne ? » — **n'a pas été posée** sur un encodeur multimodal.

**Nouveauté.** Moyenne→élevée. Question nette, peu coûteuse, originale dans sa formulation mécaniste.

**Pertinence neuro.** Connecte à une vraie question : la variabilité inter-individuelle de l'organisation fonctionnelle est-elle **de basse dimension** et **où** s'exprime-t-elle (lecture vs représentation) ? Avec 4 sujets, les conclusions « populationnelles » restent **limitées** — d'où le statut de satellite.

**Hypothèses falsifiables.**
- **H5.1** Le subject embedding est de **rang effectif faible** ; échanger l'embedding entre sujets dégrade l'encodage de façon **structurée** (régions multimodales/associatives plus que sensorielles).
- **H5.2** Ablater le subject embedding *à l'entrée* (le mettre à 0/moyenne) mais garder le readout conditionné → si la perte est récupérable par le readout seul, l'effet interne est négligeable (l'embedding ≈ biais de lecture). Sinon il **module le calcul interne** (mesurable par divergence des activations couche par couche, RSA).
- **H5.3** La géométrie des embeddings sujets corrèle avec une métrique indépendante de similarité inter-cerveaux (ISC, fingerprinting).

**Risques.** n=4 (puissance statistique faible pour des claims inter-individuels) ; risque que la réponse soit « surtout un biais de lecture » (résultat néanmoins publiable car *négatif informatif*).

**Scores** — Nouveauté 3,5 · Neuro 3,5 · Falsifiabilité 5 · Faisabilité 5 · Anti-circularité 4. **Verdict : Étude B (satellite), ou section forte d'un papier « méthodes/mécanisme ».**

---

### Piste 6 — Routage des représentations (directions du résiduel → régions)

**Idée.** Quelles directions du résiduel influencent quelles régions ; tester (et non supposer) « direction = aire ».

**Littérature & antériorité.** Hypothèse de linéarité/superposition (Elhage 2022, Park et al. 2023 *linear representation hypothesis*) ; readout linéaire conditionné = essentiellement la matrice finale. La mise en garde « ne pas supposer direction=aire » est **saine** mais **C4** : le readout *étant linéaire*, une grande partie de la réponse est analytiquement lisible (SVD de la matrice de readout, recouvrement des sous-espaces par parcelle).

**Nouveauté.** Faible en standalone (recouvre 2/3/4). L'angle non trivial : **la géométrie de readout est-elle alignée sur l'organisation corticale** (parcelles voisines / même réseau ⇒ directions proches), i.e. le modèle réinvente-t-il une topographie ? Mais c'est mince.

**Hypothèses falsifiables.** H6 : la similarité cosinus entre lignes de readout de deux parcelles prédit leur co-appartenance à un réseau de Yeo-7/17 et leur proximité sur le gradient principal. Réfutation : pas de structure au-delà du hasard.

**Risques.** Surtout mécaniquement superficiel (lecture linéaire) ; conclusions « le modèle code X linéairement » ↛ neuro.

**Scores** — Nouveauté 2 · Neuro 2,5 · Falsifiabilité 4 · Faisabilité 5 · Anti-circularité 3. **Verdict : fold-in. Devient une *analyse de contrôle/géométrie* dans l'Étude A (alignement readout ↔ gradient/réseaux).**

---

### 3.7 Tableau de synthèse

| Piste | Nouv. | Neuro | Falsif. | Faisab. | Anti-circ. | Verdict |
|---|---|---|---|---|---|---|
| 1 TRW | 2 | 3 | 4 | 4 | 2 | Écarter (→ §A annexe) |
| 2 Probes sémantiques | 2 | 2 | 3 | 3 | 2 | Écarter (→ outil) |
| 3 SAE | 3 | 2,5 | 3 | 2 | 2 | Extension risquée |
| **4 Circuits multimodaux** | **4,5** | **4** | **5** | **5** | **3,5** | **Socle (Étude A)** |
| **5 Sujet** | **3,5** | **3,5** | **5** | **5** | **4** | **Satellite (Étude B)** |
| 6 Routage | 2 | 2,5 | 4 | 5 | 3 | Fold-in (contrôle) |

---

## 4. Une piste alternative, potentiellement plus forte

**Proposition (intègre 4 + 6 + ancrage neuro) :**

> **« Le cerveau lie-t-il les modalités là où la théorie le prédit ? Une cartographie *causale*, *cross-dataset* et *gradient-ancrée* de l'intégration multisensorielle, dérivée de TRIBE. »**

L'idée force : ne pas faire « de la mech-interp pour faire de la mech-interp », mais utiliser TRIBE comme **générateur d'hypothèses neuroscientifiques falsifiables**. Le modèle produit une **carte de nécessité causale de l'intégration** ; cette carte devient une *prédiction* que l'on confronte :
1. à une **théorie a priori** : gradient principal unimodal→transmodal (Margulies et al. 2016, *PNAS*), hiérarchie de Mesulam 1998, hubs multisensoriels (STS — Beauchamp 2004 ; jonction temporo-pariétale) ;
2. à des **données indépendantes** : généralisation à des films OOD et idéalement un autre dataset naturaliste (Narratives — Nastase et al. 2021 ; ou les films Algonauts OOD : *Pulp Fiction*, *Princess Mononoke*, *Planet Earth*, *Charlie Chaplin* — déjà fournis et de structure multimodale très variée, incl. muet) ;
3. à un **contrefactuel de la neuroscience** : les zones où l'intégration est causalement nécessaire dans le modèle devraient correspondre aux zones où les manipulations cross-modales (congruent vs incongruent) modulent le BOLD dans la littérature.

**Pourquoi c'est plus fort que les pistes initiales :** (i) ça répond à une question que les neurosciences se posent *indépendamment du modèle* (où/comment se fait l'intégration multisensorielle naturaliste) ; (ii) le résultat est causal, pas descriptif ; (iii) la validation cross-dataset casse la circularité ; (iv) ça **upgrade** explicitement le résultat phare de TRIBE (multimodalité corrélationnelle) en résultat mécaniste, ce qui parle à la fois à la communauté interprétabilité (NeurIPS/ICLR) et neuro (Neuron/J. Neurosci.).

C'est cette synthèse qui constitue l'**Étude A** ci-dessous.

---

## 5. Sélection finale

- **Étude A (phare)** : intégration multimodale causale (piste 4 + 6 + alternative §4). *Priorité 1.*
- **Étude B (satellite)** : mécanisme du conditionnement par sujet (piste 5). *Priorité 2, publiable seul ou en companion.*
- **Extension exploratoire** : features SAE multimodales causales (piste 3) — seulement si A donne des signaux d'interaction non additifs nets et le temps le permet.
- **Écartées** : 1 et 2 en standalone (déjà faites/descriptives) ; 6 absorbée dans A.

---

## 6. Protocoles expérimentaux détaillés

### Préliminaires communs (rigueur)

- **Modèle analysé** : réentraîner **un seul** modèle TRIBE reproductible (pas l'ensemble de 1000 ; pas de SWA si possible), graine fixée, sur les 4 sujets, en suivant le repo `facebookresearch/algonauts-2025`. Conserver aussi les **encodeurs unimodaux** réentraînés (texte-seul, audio-seul, vidéo-seul) comme références.
- **Splits** : entraînement sur *Friends* S1–6 + films d'entraînement ; **validation** held-out ; **test in-distribution** = *Friends* S7 ; **test OOD** = films Algonauts (*Pulp Fiction, Princess Mononoke, Passe-partout, World of Tomorrow, Planet Earth, Charlie Chaplin*). Validation cross-dataset : **Narratives/Nastase 2021** si re-parcellable en Schaefer-1000 (sinon, traiter comme extension).
- **Métrique de base** : Pearson par parcelle, **normalisé par le plafond de bruit** (films vus 2×, *Hidden Figures*/*Life*) → ρ_norm (Schoppe 2016). Toujours rapporter ρ brut **et** ρ_norm.
- **Atlas/régionalisation** : Schaefer-1000 ; agrégation en **réseaux de Yeo-7/17** ; **gradient principal** (Margulies 2016) calculé sur la connectivité de groupe ou importé ; cartes projetées sur fsaverage5.
- **Statistiques** : tests par permutation à travers le temps en respectant l'**autocorrélation** du BOLD (block/circular-shift permutation, pas de permutation i.i.d. — l'HRF induit une forte autocorrélation) ; correction multiple par **FDR (Benjamini-Hochberg)** sur 1000 parcelles ; intervalles par **bootstrap sur les runs/sessions** ; effets inter-sujets en effets aléatoires (n=4 ⇒ rapporter individuellement + agrégé, ne pas sur-vendre les tests de groupe).

---

### Étude A — Cartographie causale de l'intégration multimodale

**A0. Réplication corrélationnelle (sanity check).** Reproduire les cartes de TRIBE (dominance par modalité ; gain multimodal vs meilleur unimodal). *Critère* : retrouver le pic associatif et le déficit V1.

**A1. Effet causal d'une modalité (resample ablation / mean-ablation).**
- *Manipulation* : pour chaque modalité m, remplacer son jeton d'entrée par (a) zéro (comme modality dropout), (b) **moyenne sur le dataset** (mean-ablation, recommandé — évite l'OOD du zéro, cf. Wang 2022), (c) **resample** depuis un autre moment/film (resample ablation — préserve les statistiques marginales).
- *Mesure* : ΔPearson par parcelle = effet causal de m. Comparer les 3 schémas (robustesse).
- *Sortie* : carte d'« indispensabilité » de chaque modalité (version causale de la Fig. 5a corrélationnelle).

**A2. Effet causal de l'INTERACTION (le cœur).**
- Définir un **indice de super-additivité causale** par parcelle :
  `I = effet(ablater audio ∧ vidéo ensemble) − [effet(ablater audio) + effet(ablater vidéo)]`
  (et analogues texte-vidéo, texte-audio). I≠0 ⇒ intégration non additive *dans le modèle*.
- *Patching croisé* : remplacer le jeton vidéo par celui d'un autre stimulus tout en gardant audio/texte (et réciproque) ⇒ mesurer la dépendance contextuelle.
- **H4.1/H4.2** : I significativement >0 et concentré en cortex associatif/STS ; carte ≠ somme unimodale.

**A3. Localisation fine (têtes & positions).**
- *Activation patching* sur les 64 (8×8) têtes et sur les jetons de modalité : path patching (Wang 2022) entre jeton de modalité source et la sortie d'une parcelle cible.
- Identifier les têtes dont le patching affecte le plus les parcelles associatives vs sensorielles. *Attention C1* : présenter comme « composants causaux », pas « circuit complexe ».

**A4. Ancrage neuroscientifique (anti-descriptif, anti-circularité).**
- **H4.3** : régresser I (et l'effet multimodal) sur la **position de la parcelle dans le gradient principal** (Margulies) et sur l'appartenance Yeo. Prédiction : monotone croissante unimodal→transmodal.
- Test d'enrichissement dans des **ROI a priori** : STS/STG, TPJ, préfrontal, vs V1/A1 (Stein & Stanford 2008 ; Beauchamp 2004).
- **Alignement readout↔cortex (ex-piste 6)** : similarité des lignes de readout entre parcelles ↔ co-appartenance réseau / proximité gradient (contrôle de géométrie).

**A5. Validation hors échantillon / hors dataset (H4.4).**
- Recalculer I sur films OOD (dont **muet** = *Charlie Chaplin* : l'intégration audio devrait *chuter* ; *Planet Earth* : peu de parole ⇒ texte moins nécessaire). Prédictions de signe **falsifiables** par le contenu.
- Si faisable : reproduire la carte sur un dataset indépendant (Narratives) ⇒ la carte d'intégration n'est pas un artefact CNeuroMod.

**Contrôles indispensables.**
- **Contrôle de SNR/plafond de bruit** : I doit survivre la normalisation par plafond (sinon I suit juste la fiabilité régionale).
- **Contrôle de corrélation des features** : audio/vidéo/texte sont *corrélés* dans les films ⇒ une ablation peut « marcher » via redondance, pas via intégration. Mesurer la redondance (information partielle / régression partielle) et distinguer **redondance** vs **synergie** (cadre PID — Williams & Beer 2010 ; Luppi et al. 2022 pour le cerveau).
- **Contrôle « tête vs encodeurs »** (C2/C3) : refaire A1–A2 avec encodeurs unimodaux gelés *identiques* mais sans Transformer (lecture linéaire) ⇒ montrer que l'interaction nécessite la tête non linéaire (lien avec l'ablation 0,31→0,23).
- **Contrôle de modèle nul** : modèle entraîné sur BOLD *permuté temporellement* ⇒ I doit s'effondrer.

**Métriques** : ΔPearson, ΔPearson normalisé, indice I, AUC de discrimination associatif/sensoriel, corrélation de Spearman I↔gradient, taille d'effet (Cohen's d inter-sujets), part de variance synergique (PID).

**Résultats qui *soutiendraient*** l'hypothèse : I>0 localisé en associatif/STS, monotone le long du gradient, répliqué OOD + dataset indépendant, dépendant de la tête non linéaire, robuste aux 3 schémas d'ablation et au plafond de bruit. **Résultats qui la *réfuteraient*** : I≈0 partout, ou I non spécifique spatialement, ou expliqué par la seule redondance des features, ou non répliqué OOD.

---

### Étude B — Mécanisme du conditionnement par sujet

**B1. Géométrie des embeddings sujets.** Rang effectif (PCA / participation ratio) des 4 vecteurs ; distances ; relation à des métriques externes (ISC pairwise, fingerprinting Finn 2015).

**B2. Échange/contrefactuel (subject swap).** Encoder le sujet i avec l'embedding du sujet j ⇒ ΔPearson par parcelle. **H5.1** : dégradation *structurée* (associatif > sensoriel). Carte de « sensibilité au sujet ».

**B3. Lecture vs calcul interne (la vraie question).**
- *Ablation entrée* : embedding sujet → moyenne, **readout conditionné conservé**. Si la perte est ~récupérable ⇒ l'embedding agit surtout en amont du calcul mais le readout suffit ⇒ effet « lecture ».
- *Mesure interne* : pour un même stimulus, divergence des activations couche-par-couche entre conditionnements sujet (RSA, distance représentationnelle, CKA). **H5.2** : si les représentations internes divergent significativement *avant* le readout ⇒ le sujet **module le calcul**, pas seulement la lecture. Localiser la couche d'apparition de la divergence.
- *Décodage du sujet* depuis les activations internes par couche (probe) ⇒ où l'identité sujet devient linéairement décodable.

**B4. Contrôles.** n=4 ⇒ rapporter chaque sujet ; modèle nul (embeddings sujets permutés) ; vérifier que la sensibilité au sujet ≠ simple différence de SNR entre sujets.

**Résultats soutenant H5 (« module le calcul »)** : divergence représentationnelle interne croissante avec la profondeur, non récupérable par readout seul, structurée par réseau. **Réfutation** : aucune divergence interne au-delà du readout ⇒ l'embedding est un biais de lecture de bas rang (résultat négatif, publiable et utile).

---

## 7. Plan d'article (Étude A — phare)

- **Titre provisoire.** *Where does the cortex bind the senses? A causal map of multimodal integration derived from a trimodal brain encoder.* (Alt. : *From correlation to causation in multimodal brain encoding.*)
- **Question scientifique.** Où, et selon quelle organisation hiérarchique, l'intégration multisensorielle est-elle *causalement nécessaire*, telle que révélée par un encodeur trimodal état-de-l'art — et cette carte est-elle cohérente avec la théorie corticale et des données indépendantes ?
- **Hypothèses.** H4.1–H4.4 (§6).
- **Travaux connexes.** Encodage cérébral naturaliste (Huth 2016 ; Nastase 2021 ; Caucheteux & King 2022 ; Antonello 2023) ; TRIBE et Algonauts 2025 ; intégration multisensorielle (Beauchamp 2004 ; Stein & Stanford 2008 ; Ghazanfar & Schroeder 2006) ; gradients/hiérarchie corticale (Mesulam 1998 ; Margulies 2016) ; interprétabilité causale (Meng 2022 ; Wang 2022 ; Heimersheim & Nanda 2024) ; PID/synergie (Williams & Beer 2010 ; Luppi 2022).
- **Méthodes.** §6 (A0–A5 + contrôles).
- **Expériences.** Cartes causales par modalité et d'interaction ; analyse par têtes ; régression sur gradient ; enrichissement ROI ; réplication OOD + cross-dataset ; PID synergie/redondance.
- **Résultats attendus.** Carte d'intégration causale concentrée en cortex associatif/STS, monotone le long du gradient principal, dominée par la **synergie** (pas la redondance) en transmodal, répliquée OOD, dépendante de la non-linéarité de la tête.
- **Limites.** Modèle ≠ cerveau ; parcellation grossière (1000) ; 4 sujets ; spatialité visuelle perdue (C5) ; TRW héritées des encodeurs (C2) ; le patching teste la *nécessité dans le modèle*, à valider biologiquement.
- **Discussion.** Ce que le modèle *suggère* vs *démontre* ; prédictions pour l'intracrânien/MEG ; pistes vers prédiction voxel-wise et lésion in-silico.
- **Reproductibilité.** Code + cartes + checklist statistique en supplément.

**Découpage publication.** A → venue ML/neuro-IA (résultat causal + méthode) ; B → companion ou section. Combiner A+B pour une soumission journal neuro plus ambitieuse.

---

## 8. Revues et conférences cibles

| Cible | Adéquation | Angle à mettre en avant |
|---|---|---|
| **NeurIPS / ICLR / ICML** | Élevée | Méthode causale d'interprétabilité d'encodeurs cérébraux + résultat ; workshops *NeuroAI*, *UniReps*, *XAI*, *Interpretable ML* |
| **ICLR (track principal)** | Élevée | Si l'accent est « causal interpretability of foundation-model-based brain encoders » |
| **CCN (Cognitive Computational Neuroscience)** | Très élevée | Public exactement à l'intersection ; idéal pour visibilité communautaire |
| **Neuron / Nature Neuroscience** | Moyenne-élevée (barre haute) | Seulement si validation cross-dataset/biologique solide (H4.4) ; vendre la *découverte neuro*, pas la méthode |
| **PNAS** | Moyenne | Si le message « gradient + synergie » est net et général |
| **eLife / J. Neurosci. / NeuroImage / Imaging Neuroscience** | Élevée | Voie journal réaliste pour un résultat neuro solide mais incrémental |
| **TMLR** | Bonne | Si résultat surtout méthodologique, sans contrainte de nouveauté « flashy » |

Stratégie : viser **CCN + un workshop NeurIPS/ICLR** d'abord (feedback rapide, communauté), puis journal (*Imaging Neuroscience*/*NeuroImage*, ou *Neuron* si validation externe forte).

---

## 9. Risques transversaux & checklist de rigueur

1. **Modèle ≠ cerveau.** Formuler systématiquement « TRIBE implique que… » ; tout claim neuro doit avoir une validation externe ou un ancrage théorique a priori.
2. **Circularité de l'encodage.** Le modèle refitte le BOLD ⇒ privilégier prédictions OOD/cross-dataset et signes prédits par le contenu (muet, documentaire).
3. **TRW/sémantique héritées des encodeurs gelés** (C2/C3) ⇒ toujours comparer tête vs encodeurs ; ne pas attribuer à TRIBE ce qui vient de Llama/V-JEPA.
4. **Corrélation des modalités** ⇒ distinguer redondance vs synergie (PID) ; ablations multiples (zero/mean/resample).
5. **Autocorrélation du BOLD** ⇒ permutations par blocs, pas i.i.d.
6. **n=4 sujets** ⇒ pas de sur-généralisation populationnelle ; rapporter par sujet.
7. **Plafond de bruit** ⇒ toujours normaliser ; ne pas confondre effet causal et fiabilité régionale.
8. **Sur-interprétation mech-interp** (C1) ⇒ « composants causaux » plutôt que « circuits » ; reconnaître la faible profondeur.
9. **Reproductibilité** ⇒ un modèle unique, pas l'ensemble de 1000 ; graines ; code public.
10. **Ce qui est démontré / suggéré / spéculatif** ⇒ étiqueter explicitement dans le texte.

---

## 10. Références clés (à compléter/vérifier en BibTeX)

**TRIBE & challenge** — d'Ascoli, Rapin, Benchetrit, Banville, King, *TRIBE*, arXiv:2507.22229 (2025) ; Gifford et al., *Algonauts 2025* ; Boyle et al., *Courtois NeuroMod*.
**Encodeurs gelés** — Grattafiori et al. 2024 (Llama 3) ; Chung et al. 2021 (Wav2Vec-BERT/w2v-BERT) ; Assran et al. 2025 (V-JEPA 2).
**Encodage naturaliste / brain alignment** — Huth et al. 2016 (Nature) ; Yamins & DiCarlo 2014 ; Schrimpf et al. 2018 (Brain-Score) ; Caucheteux & King 2022 ; Goldstein et al. 2022 ; Antonello et al. 2023 (*Scaling laws for language encoding*, arXiv:2305.11863) ; Tang et al. 2023 (decoding) ; Nastase et al. 2021 (*Narratives*) ; Chung et al. 2023 (arXiv:2310.07106).
**TRW** — Hasson et al. 2008 ; Lerner et al. 2011 ; Honey et al. 2012 ; Chien & Honey 2020 ; Jain & Huth 2018 (NeurIPS) ; Toneva & Wehbe 2019 ; Baldassano et al. 2017.
**Multisensoriel & hiérarchie corticale** — Beauchamp 2004 ; Calvert 2001 ; Ghazanfar & Schroeder 2006 ; Stein & Stanford 2008 ; Mesulam 1998 ; Margulies et al. 2016 (PNAS, gradient principal) ; Williams & Beer 2010 (PID) ; Luppi et al. 2022.
**Variabilité inter-sujets** — Haxby et al. 2011 (hyperalignment) ; Chen et al. 2015 (SRM) + arXiv:1909.12537 ; Finn et al. 2015 (fingerprinting) ; arXiv:2006.15802.
**Interprétabilité mécaniste** — Elhage et al. 2021/2022 ; Olsson et al. 2022 ; Meng et al. 2022 (ROME) ; Wang et al. 2022 (IOI) ; Heimersheim & Nanda 2024 (arXiv:2404.15255) ; Park et al. 2023 (linear representation) ; SAE : Cunningham 2023, Bricken 2023, Templeton 2024, Gao 2024, Lieberum 2024 (Gemma Scope), Marks 2024 ; *Prisma* (arXiv:2504.19475) ; *Interpreting Brain Responses with Sparse Features from LMs* (arXiv:2606.06857).
**Concurrents Algonauts/encodeurs récents** — *MIRAGE* (arXiv:2605.29850) ; *Multimodal Seq2Seq Transformer* (arXiv:2507.18104) ; *MEG-fMRI encoding* (arXiv:2510.09415) ; *fMRI-LM* (arXiv:2511.21760).

*(Vérifier années/venues exactes et compléter les DOI avant soumission ; certaines réfs ont été confirmées via arXiv, d'autres reposent sur la littérature établie et doivent être re-sourcées en BibTeX.)*
