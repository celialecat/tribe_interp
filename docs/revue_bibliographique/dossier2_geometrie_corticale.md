# Dossier 2 — TRIBE comme laboratoire virtuel des principes computationnels du cortex

*Approche **neurosciences d'abord**. Question directrice : si TRIBE prédit correctement l'activité corticale, quelles propriétés de son organisation interne pourraient refléter des principes généraux du cortex — et lesquelles constituent des prédictions nouvelles et testables expérimentalement ?*

*Document de cadrage scientifique, sans implémentation. À lire après le Dossier 1 (architecture de TRIBE, contraintes C1–C6).*

---

## 0. Avertissements épistémiques (à garder en tête dans tout le document)

Trois mises en garde structurent l'ensemble. Je les nomme pour pouvoir y renvoyer.

- **(E1) Trois « populations » distinctes, à ne jamais confondre.** Quand on parle de « représentations de TRIBE », il faut préciser *laquelle* :
  - **P_enc** : activations des encodeurs **gelés** (Llama-3.2-3B, Wav2Vec-BERT-2.0, V-JEPA 2). Étudier leur géométrie = étudier les modèles de fondation (champ déjà peuplé).
  - **P_fus** : le **flux résiduel** de la tête Transformer (8 couches, d=1024, 3 jetons de modalité/pas de temps). C'est ce que TRIBE *apprend*. Petit, mais c'est le seul lieu de calcul propre à TRIBE.
  - **P_bold** : les **1 000 parcelles prédites**. C'est la « sortie cerveau ». Mais la lecture étant **linéaire** (matrice de readout conditionnée par sujet), la géométrie de P_bold est une **image linéaire** de P_fus. ⇒ Étudier la géométrie de P_bold revient largement à étudier celle de P_fus à travers une projection linéaire connue. À dire explicitement.
- **(E2) Circularité de l'encodage.** TRIBE est entraîné à **refitter le BOLD**. La géométrie de P_bold ressemblera nécessairement à celle des données BOLD. Donc « TRIBE montre que le cortex a la géométrie G » est **vide** si G est déjà dans les données. La valeur scientifique vient de : (a) propriétés *émergentes du calcul* (présentes dans P_fus, pas triviales dans les features), (b) **prédictions hors-échantillon/hors-dataset**, (c) confrontation à une **théorie a priori** indépendante.
- **(E3) Le cortex n'est pas un Transformer.** Toute analogie (têtes ↔ aires, résiduel ↔ population neuronale, profondeur ↔ hiérarchie) est une **métaphore opérationnelle**, à tester, pas une identité. Les mécanismes (attention softmax, LayerNorm) n'ont pas d'équivalent biologique direct. Étiqueter systématiquement *démontré sur le modèle* / *suggéré sur le cerveau* / *spéculatif*.

**Corollaire méthodologique central.** Les outils géométriques les plus précieux sont ceux qui s'appliquent **à la fois** aux représentations du modèle **et** aux données neuronales avec la *même* définition opérationnelle — car ils permettent une comparaison non circulaire et une prédiction transférable. Les deux champions : **CCGP** (cross-condition generalization performance) et **shattering dimensionality** (Bernardi et al. 2020), ainsi que **RSA** (Kriegeskorte 2008) et la **dimensionnalité participative** (participation ratio ; Gao & Ganguli ; Stringer et al. 2019). C'est le fil rouge du Dossier (et la base de la question phare en Partie V).

---

## PARTIE I — Revue des grandes hypothèses en neurosciences computationnelles

*Format pour chacune : (a) ce qu'elle affirme, (b) fondateurs + récents, (c) ce qui est établi, (d) ce qui reste ouvert.*

### I.1 Organisation des représentations corticales (cadre général)

- **(a)** Le cortex encode l'information sensorielle/cognitive dans des **patterns d'activité de populations**, organisés par des principes (topographie, hiérarchie, gradients, parcimonie/efficacité).
- **(b)** Hubel & Wiesel 1962 (colonnes, sélectivité) ; Felleman & Van Essen 1991 (hiérarchie anatomique) ; Mesulam 1998 (du sensoriel au transmodal) ; Barlow 1961 / efficient coding ; Kriegeskorte & Kievit 2013 (representational geometry comme niveau d'analyse) ; Margulies et al. 2016 (gradient principal macroscopique).
- **(c) Établi** : topographie sensorielle (rétinotopie, tonotopie, somatotopie) ; hiérarchie visuelle ventrale ; existence de gradients fonctionnels à grande échelle.
- **(d) Ouvert** : principe unificateur du codage en cortex *associatif* / naturaliste ; comment concilier modularité (aires catégorielles) et codage distribué ; quelle est la « bonne » géométrie de lecture.

### I.2 Codage distribué vs localisé

- **(a)** Un concept est-il porté par quelques unités dédiées (codage local, « grand-mère ») ou par un pattern distribué sur de nombreuses unités (codage de population) ?
- **(b)** Barlow (sparse coding) ; **Haxby et al. 2001** (Science : objets représentés de façon **distribuée et superposée** dans le cortex temporal ventral, y compris dans les voxels *hors* régions catégorielles) ; **Kanwisher** (FFA/PPA : modules catégoriels relativement localisés) ; Quiroga et al. 2005 (cellules « concept » très sélectives dans le lobe temporal médian) ; population doctrine (Yuste 2015 ; Saxena & Cunningham 2019).
- **(c) Établi** : *les deux* coexistent — sélectivité catégorielle régionale **et** information distribuée fine ; l'information décodable s'étend au-delà des « modules ».
- **(d) Ouvert** : degré de distribution selon le niveau hiérarchique et la modalité ; rôle fonctionnel des unités très sélectives vs distribuées ; dépendance à la tâche.

### I.3 Géométrie des espaces de représentation

- **(a)** La structure géométrique (distances, angles, courbure, dimension) des représentations détermine ce qui est *lisible* en aval et *généralisable*.
- **(b)** **Kriegeskorte et al. 2008** (RSA) ; Kriegeskorte & Kievit 2013 ; Chung, Lee & Sompolinsky 2018 (capacité de séparation linéaire des « manifolds objets ») ; **Bernardi et al. 2020** (Cell : *geometry of abstraction*, CCGP & shattering dimensionality dans PFC/HPC/ACC) ; Sorscher et al. 2022 (geometry et few-shot).
- **(c) Établi** : la géométrie représentationnelle prédit le comportement et la généralisation ; RSA est un pont robuste modèle↔cerveau.
- **(d) Ouvert** : géométrie du cortex *associatif* en condition naturaliste multimodale ; trade-off abstraction (basse dim, généralisable) vs expressivité (haute dim) à l'échelle de tout le cortex.

### I.4 Sous-espaces neuronaux

- **(a)** Différentes variables/computations occupent des **sous-espaces** (souvent quasi-orthogonaux) du même espace d'activité ; la communication inter-aires passe par des **sous-espaces de communication**.
- **(b)** **Mante et al. 2013** (Nature : intégration dépendante du contexte ; sélection par sous-espaces dans PFC) ; Kaufman et al. 2014 (output-null subspaces, préparation motrice) ; **Semedo et al. 2019** (communication subspaces V1–V2) ; Elsayed et al. 2016.
- **(c) Établi** : variables multiples coexistent dans des sous-espaces séparables ; sous-espaces nuls protègent le mouvement durant la préparation.
- **(d) Ouvert** : géométrie des sous-espaces multimodaux (vision/audio/langage partagent-ils un sous-espace ?) ; orthogonalité vs intrication selon la région.

### I.5 Mixed selectivity (sélectivité mixte)

- **(a)** De nombreux neurones (surtout préfrontaux) répondent à des **conjonctions non linéaires** de variables, plutôt qu'à une seule. La **mixed selectivity non linéaire** augmente la **dimensionnalité** de la représentation et permet une lecture linéaire flexible de nombreuses tâches.
- **(b)** **Rigotti et al. 2013** (Nature) ; **Fusi, Miller & Rigotti 2016** (*why neurons mix*) ; tension avec Bernardi et al. 2020 (le cortex combine **haute dimension** ET **format abstrait/factorisé** — « avoir le beurre et l'argent du beurre »).
- **(c) Établi** : mixed selectivity non linéaire répandue en PFC ; corrèle avec performance comportementale ; sa perte prédit l'erreur.
- **(d) Ouvert** : distribution de la mixed selectivity le long de la hiérarchie corticale entière en naturaliste ; comment le cerveau maintient *à la fois* généralisation (abstraction) et expressivité (haute dim) ; quelles conjonctions multimodales sont mixées.

### I.6 Représentations compositionnelles

- **(a)** Les représentations complexes sont **construites par combinaison** de primitives réutilisables ; idéalement de façon (quasi-)systématique/additive (factorisation, disentanglement) permettant la généralisation à des combinaisons nouvelles.
- **(b)** Fodor & Pylyshyn 1988 (systématicité) ; Smolensky (tensor product representations) ; Frankland & Greene 2020 (composition sémantique dans le cortex) ; Behrens et al. 2018 (codes structurés, *factorized* cognitive maps) ; Whittington et al. 2020 (TEM, factorisation espace/objet) ; en IA : Lake & Baroni 2018, Higgins (disentanglement).
- **(c) Établi (partiellement)** : indices de codes factorisés (grid cells × object cells ; addition de représentations sémantiques) ; généralisation compositionnelle limitée chez l'humain.
- **(d) Ouvert** : à quel point le cortex naturaliste est **additif** vs **non linéaire** dans la composition multimodale ; existence de « directions » réutilisées trans-concepts à l'échelle du cortex entier.

### I.7 Hiérarchie corticale

- **(a)** Traitement organisé en niveaux, du sensoriel concret au transmodal abstrait, avec des échelles spatiales/temporelles croissantes.
- **(b)** Felleman & Van Essen 1991 ; Hubel & Wiesel ; **DiCarlo & Cox 2007 / Yamins et al. 2014** (hiérarchie ventrale ↔ couches de CNN) ; **Mesulam 1998** ; **Margulies et al. 2016** (gradient principal unimodal→transmodal) ; Huth et al. 2016 (atlas sémantique) ; Hasson et al. 2008 (hiérarchie de fenêtres temporelles).
- **(c) Établi** : hiérarchie visuelle ↔ profondeur des réseaux ; gradient macroscopique reproductible ; hiérarchie de timescales.
- **(d) Ouvert** : nature du gradient en multimodal ; la profondeur d'un Transformer trimodal récapitule-t-elle le gradient ; statut « computationnel » (vs descriptif) du gradient.

### I.8 Intégration multimodale

- **(a)** Le cerveau combine vision/audition/langage en représentations cohérentes ; débat circuits dédiés (hubs) vs représentations **supramodales** distribuées.
- **(b)** Stein & Stanford 2008 (colliculus, super-additivité) ; **Beauchamp 2004** (STS hub audiovisuel) ; Ghazanfar & Schroeder 2006 (« le néocortex est-il essentiellement multisensoriel ? ») ; codes sémantiques amodaux (Fairhall & Caramazza 2013) ; McGurk (intégration obligatoire).
- **(c) Établi** : STS/STG comme zone d'intégration audiovisuelle ; super-additivité ; influences cross-modales précoces.
- **(d) Ouvert** : sous-espace partagé vs circuits dédiés ; où se situe la frontière modal→supramodal ; intégration naturaliste continue (vs stimuli contrôlés).

### I.9 Dynamique temporelle des représentations

- **(a)** Les représentations sont-elles **stables** (codage stationnaire) ou **dynamiques** (codage qui « tourne » dans le temps tout en restant décodable) ?
- **(b)** Churchland et al. 2012 (rotational dynamics, moteur) ; **Stokes et al. 2013** (dynamic coding, PFC) ; **Murray et al. 2017** (stable vs dynamic subspaces) ; hiérarchie de timescales intrinsèques (Murray et al. 2014).
- **(c) Établi** : coexistence de composantes stables et dynamiques ; timescales intrinsèques croissants le long de la hiérarchie.
- **(d) Ouvert** : structure dynamique en naturaliste continu ; lien dynamique↔fenêtres temporelles↔hiérarchie.

### I.10 Manifolds neuronaux

- **(a)** L'activité de population vit sur une **variété (manifold) de basse dimension** par rapport au nombre de neurones ; le calcul = trajectoires sur ce manifold.
- **(b)** **Gallego et al. 2017, 2018, 2020** (manifolds moteurs stables, préservés dans le temps/individus) ; Jazayeri & Afraz 2017 ; Chung & Abbott 2021 (revue).
- **(c) Établi** : manifolds de basse dim robustes en cortex moteur ; alignables entre individus/sessions.
- **(d) Ouvert** : existence/structure de manifolds en cortex *associatif* et en naturaliste multimodal ; dimension intrinsèque réelle (cf. débat avec Stringer).

### I.11 Sous-espaces neuronaux de basse dimension

- **(a)** La dimension *effective* de l'activité est faible (peu de PC dominent la variance) — ou pas.
- **(b)** Gao & Ganguli 2015 (la dim mesurée dépend de la complexité de tâche/échantillonnage) ; **Stringer et al. 2019** (Nature : en réalité **haute dimension**, spectre en loi de puissance ~1/n, optimal pour un code lisse et expressif) ; participation ratio comme mesure.
- **(c) Établi** : la « basse dim » est en partie un artefact de tâches simples ; en stimulation riche, la dimension est élevée mais structurée (power law).
- **(d) Ouvert** : exposant de la loi de puissance selon région/modalité ; lien dimension↔généralisation↔hiérarchie en cortex humain.

### I.12 Modèles géométriques du cortex (courbure, gradients, hyperbolique)

- **(a)** Au-delà de l'euclidien : géométries **hyperboliques** (capacité exponentielle pour les hiérarchies/arbres), **gradients continus**, structures topologiques.
- **(b)** Zhang et al. / Chaudhuri (hyperbolique pour cartes hippocampiques) ; Tabaghi & Dokmanić (hyperbolic embeddings) ; topologie : Giusti et al. 2015, Curto 2017 (homologie persistante, structure des codes neuronaux) ; gradients : Margulies 2016 ; Huntenburg et al. 2018.
- **(c) Établi** : structure topologique des grid/place cells (tore) ; gradients reproductibles.
- **(d) Ouvert** : géométrie hyperbolique en cortex sensoriel/associatif ; pertinence pour les représentations sémantiques naturalistes.

**Synthèse Partie I.** Les questions vraiment **ouvertes** convergent vers : *quelle est la géométrie (dimension, abstraction, mixité, composition, dynamique) du cortex **associatif** en condition **naturaliste multimodale**, et comment varie-t-elle le long de la **hiérarchie** ?* C'est précisément le régime que TRIBE modélise (et qu'aucune électrophysiologie humaine naturaliste trimodale whole-brain ne couvre). D'où l'opportunité.

---

## PARTIE II — Tester ces propriétés dans TRIBE (les 7 hypothèses)

*Format : (1) importance neuro, (2) littérature, (3) déjà fait dans un modèle d'encodage ?, (4) TRIBE est-il un bon testbed ?, (5) expérience, (6) stats, (7) contrôles, (8) ablation/causalité.*

### Hyp. 1 — Représentations distribuées (et gradient de distribution par couche/modalité)

1. **Importance** : trancher distribué vs local, et caractériser comment la « densité » du code évolue (I.2).
2. **Littérature** : Haxby 2001 ; sparse coding ; en DL : sélectivité de classe vs distribuée (Morcos et al. 2018 ; polysémanticité/superposition, Elhage 2022).
3. **Déjà fait ?** Le débat distribué/local est ancien en fMRI ; **pas** caractérisé comme *gradient de distribution par couche/modalité dans un encodeur trimodal*.
4. **TRIBE adapté ?** Partiellement. P_fus est petit (d=1024) ⇒ mesures de distribution OK. Mais « concept » devra être défini via probes/annotations (coûteux, bruité sur films). Attention E1 : distribution dans P_enc ≠ découverte.
5. **Expérience** : pour un ensemble de concepts annotés (visage, parole, mouvement, lieu, musique…), mesurer la **dispersion** du code par couche : (i) sparsité (Gini/kurtosis des activations), (ii) **dimension de participation** de la sous-représentation du concept, (iii) nombre de dimensions nécessaires pour décoder à 90 % de l'asymptote. Comparer P_enc (par modalité) → P_fus (par couche) → P_bold.
6. **Stats** : régression de la métrique de distribution sur l'indice de couche/profondeur ; tests par permutation respectant l'autocorrélation temporelle ; FDR sur concepts ; bootstrap sur runs.
7. **Contrôles** : modèle nul (BOLD permuté) ; contrôle SNR/plafond de bruit ; apparier le nombre d'exemples par concept (la dim mesurée dépend de l'échantillonnage — Gao & Ganguli).
8. **Causalité** : ablater les top-k dimensions du concept vs k dimensions aléatoires → effet sur l'encodage des parcelles attendues (FFA pour visages, etc.).

### Hyp. 2 — Sous-espaces géométriques par catégorie (visages, scènes, actions, émotions, langage, musique…)

1. **Importance** : orthogonalité vs intrication des sous-espaces = principe d'organisation (I.4).
2. **Littérature** : Mante 2013 ; Semedo 2019 ; sous-espaces catégoriels en IT (Chang & Tsao 2017 : face space, code axe) ; RSA.
3. **Déjà fait ?** Sous-espaces catégoriels étudiés en fMRI ventral ; **pas** systématiquement comme géométrie inter-catégories *multimodale* dans un encodeur, ni leur évolution couche par couche.
4. **TRIBE adapté ?** Oui pour P_fus/P_bold (mesures d'angles entre sous-espaces). Limite : annotations de catégories sur films ; spatialité visuelle perdue (C5) limite « scènes/objets » fins.
5. **Expérience** : estimer le sous-espace de chaque catégorie (PCA des activations conditionnées) ; mesurer **angles principaux**/overlap (subspace angles, projection metrics) et **CKA** entre catégories ; suivre l'évolution P_enc→P_fus→P_bold (orthogonalisation vs intrication).
6. **Stats** : distribution nulle des angles par rotations aléatoires/permutation ; comparaison des overlaps entre couches (test apparié) ; FDR sur paires de catégories.
7. **Contrôles** : co-occurrence des catégories dans les films (visages+parole corrélés) ⇒ régresser l'overlap sur la co-occurrence statistique ; équilibrer les tailles d'échantillon.
8. **Causalité** : projeter une activation hors du sous-espace catégorie A → effet sélectif sur les parcelles associées à A.

### Hyp. 3 — Mixed selectivity ⭐ (candidat fort)

1. **Importance** : la mixed selectivity non linéaire est *le* principe géométrique du cortex associatif/PFC (I.5) ; sa cartographie whole-brain naturaliste est **ouverte**.
2. **Littérature** : Rigotti 2013 ; Fusi 2016 ; **Bernardi 2020** (CCGP/SD) ; en multimodal : conjonctions face+voice (Perrodin et al. ; STS).
3. **Déjà fait dans un encodeur cérébral ?** **Non, à ma connaissance.** CCGP/shattering dim n'ont pas été appliqués à un encodeur cérébral multimodal ni cartographiés sur tout le cortex en naturaliste. **C'est une vraie niche.**
4. **TRIBE adapté ?** **Très bien.** On peut mesurer, par unité/direction de P_fus, la sélectivité à des conjonctions (audio∧vidéo, émotion∧mouvement, langage∧contexte visuel) ; et, crucialement, **transposer CCGP/SD à P_bold par parcelle** pour cartographier l'abstraction/dimensionnalité sur tout le cortex. E2 atténué car CCGP est une propriété *géométrique non triviale*, pas un simple refit.
5. **Expérience** : définir des variables binaires croisées (p. ex. présence de parole × présence de visage × valence). (i) **Shattering dimensionality** = fraction de dichotomies linéairement séparables (mesure d'expressivité/haute dim) ; (ii) **CCGP** = généralisation d'un classifieur d'une variable à travers les valeurs d'une autre (mesure d'abstraction/format factorisé). Calculer pour P_enc, chaque couche de P_fus, et **chaque parcelle de P_bold**. Cartographier SD et CCGP sur fsaverage5.
6. **Stats** : distributions nulles de CCGP/SD par géométries aléatoires (Bernardi 2020) ; régression de CCGP et SD sur la **position dans le gradient principal** et l'appartenance Yeo ; effets aléatoires sur 4 sujets (rapporter individuellement).
7. **Contrôles** : équilibrer les conditions (nb d'exemples par cellule du design croisé) ; contrôler la corrélation des variables dans les films (confond) ; plafond de bruit ; modèle nul (BOLD permuté → CCGP/SD doivent chuter).
8. **Causalité** : ablation des unités à forte mixed selectivity → dégradation préférentielle des parcelles associatives (vs sensorielles) ; resample ablation des conjonctions.

> **Prédiction phare falsifiable** : SD (haute dim) **et** CCGP (abstraction) augmentent *conjointement* le long du gradient unimodal→transmodal — i.e. le cortex associatif réaliserait, en naturaliste multimodal, le compromis « haute dimension + format abstrait » de Bernardi 2020, jamais cartographié whole-brain. Réfutation : CCGP plat, ou anticorrélé à SD, ou non aligné au gradient.

### Hyp. 4 — Géométrie des représentations (manifolds, clusters, gradients, hyperbolique)

1. **Importance** : déterminer la *forme* de l'espace (I.3, I.10–12).
2. **Littérature** : Kriegeskorte 2008 (RSA) ; Gallego (manifolds) ; Stringer 2019 (power law) ; homologie persistante (Giusti 2015) ; hyperbolique (Chaudhuri).
3. **Déjà fait ?** RSA modèle↔cerveau très courant ; **power-law/dimension intrinsèque et tests de courbure** rarement appliqués à un encodeur cérébral multimodal.
4. **TRIBE adapté ?** Oui pour la dimension/spectre et RSA. Hyperbolique : faisable mais spéculatif ; à présenter comme exploratoire. E1 : P_bold hérite de P_fus via map linéaire.
5. **Expérience** : (i) **spectre PCA** + exposant de loi de puissance (à la Stringer) par couche/parcelle ; (ii) **participation ratio** ; (iii) **RSA** entre couches de P_fus et réseaux corticaux ; (iv) **dimension intrinsèque** (TwoNN, MLE) ; (v) test de **courbure** (euclidien vs hyperbolique : qualité d'embedding hyperbolique, distorsion d'arbre) ; (vi) **homologie persistante** (structure topologique des représentations sémantiques).
6. **Stats** : ajustement de l'exposant + IC bootstrap ; comparaison de distorsion euclidien/hyperbolique avec nulls ; permutations.
7. **Contrôles** : dépendance dimension↔échantillonnage (Gao & Ganguli) ; bruit additif sur features (le power law doit être robuste) ; plafond de bruit.
8. **Causalité** : moins applicable (descriptif) ; coupler à ablation de PC dominantes pour tester leur nécessité.

### Hyp. 5 — Compositionnalité (additivité vs non-linéarité ; directions réutilisées)

1. **Importance** : la composition factorisée explique la généralisation (I.6).
2. **Littérature** : Smolensky ; Behrens 2018 ; Frankland & Greene 2020 ; en NLP : analogies vectorielles (Mikolov), additivité limitée.
3. **Déjà fait ?** Additivité testée en sémantique fMRI (vecteurs de mots) ; **pas** comme test systématique d'additivité multimodale dans un encodeur trimodal.
4. **TRIBE adapté ?** Oui : on peut comparer la réponse à un stimulus composite vs la somme des réponses aux composants (modality dropout facilite l'isolement). Le **modality dropout** rend TRIBE particulièrement apte à tester l'(non-)additivité inter-modale.
5. **Expérience** : (i) **test d'additivité** : R(audio+vidéo) ≈ R(audio)+R(vidéo) ? mesurer le résidu non linéaire par parcelle (lien direct avec l'indice de synergie de l'Étude A du Dossier 1) ; (ii) **directions réutilisées** : une même direction de P_fus contribue-t-elle à plusieurs concepts (cosine entre vecteurs concept) ; (iii) test de **systématicité** : généralisation à des combinaisons concept×modalité non vues à l'entraînement.
6. **Stats** : variance expliquée par modèle additif vs complet ; permutation ; FDR.
7. **Contrôles** : redondance vs synergie (PID, Williams & Beer 2010) ; co-occurrence ; plafond de bruit.
8. **Causalité** : ablation d'une direction « partagée » → effet sur tous les concepts qui la réutilisent (test de réutilisation causale).

### Hyp. 6 — Routage de l'information dans le Transformer (hubs, goulots, directions privilégiées)

1. **Importance** : comprendre le flux d'information (circuits/hubs) — analogue computationnel des hubs corticaux (I.1, connectome rich-club).
2. **Littérature** : mech-interp (Elhage 2021 ; Wang 2022 ; Meng 2022 ; Heimersheim & Nanda 2024) ; hubs corticaux (van den Heuvel & Sporns 2011, rich club).
3. **Déjà fait ?** **Non** sur un encodeur cérébral.
4. **TRIBE adapté ?** Faisable mais **profondeur faible (C1)** ⇒ « circuits » modestes. Pertinent surtout pour le **routage inter-modalités** (3 jetons) et les goulots (pooling adaptatif, projection D=1024).
5. **Expérience** : graphe d'information par **attention patterns** + **path patching** (jeton modalité → parcelle) ; identifier têtes-hubs, bande passante par couche, **goulots** (rang effectif aux points de compression : projection vers D=1024, pooling). Directions privilégiées = SVD des matrices de readout/projection.
6. **Stats** : importance causale (ΔPearson) par composant ; nulls par patching aléatoire ; FDR.
7. **Contrôles** : mean vs resample vs zero ablation ; modèle nul.
8. **Causalité** : intrinsèquement causal (patching). **Fusionne avec l'Étude A du Dossier 1.**

### Hyp. 7 — Intégration multimodale (circuits dédiés vs sous-espace partagé vs superposition linéaire) ⭐

1. **Importance** : trancher supramodal distribué vs hub dédié (I.8) — question centrale et ouverte.
2. **Littérature** : Beauchamp 2004 ; Stein & Stanford 2008 ; Ghazanfar & Schroeder 2006 ; codes amodaux.
3. **Déjà fait ?** Corrélationnel dans TRIBE (Fig. 4–5) ; **pas causalement**, ni en termes de sous-espace partagé.
4. **TRIBE adapté ?** **Oui** (cf. Dossier 1, Étude A).
5. **Expérience** : (i) **sous-espace partagé** : existe-t-il un sous-espace de P_fus où les 3 modalités projettent de façon alignée (CCA/SVCCA inter-modalités) ? (ii) **superposition linéaire vs non linéaire** : indice de synergie (Hyp. 5) ; (iii) **circuits dédiés** : têtes causalement spécifiques à une paire de modalités (path patching).
6. **Stats** : CCA significative vs null ; synergie (PID) ; effet causal localisé.
7. **Contrôles** : redondance des features ; tête non linéaire vs lecture linéaire ; OOD (film muet : intégration audio doit s'effondrer).
8. **Causalité** : centrale (Étude A).

**Synthèse Partie II.** Les candidats les plus forts, *non triviaux et non déjà faits dans un encodeur cérébral*, sont **Hyp. 3 (mixed selectivity / géométrie de l'abstraction)** et **Hyp. 7 (intégration multimodale causale)**, avec **Hyp. 4 (dimension/géométrie)** comme socle analytique transversal. Hyp. 1, 2, 5, 6 sont de bons modules de support mais faibles en standalone.

---

## PARTIE III — Statut neuroscientifique des propriétés & validation biologique

Pour chaque propriété potentiellement révélée par TRIBE, je distingue : **[D]** ce que TRIBE démontrerait *sur lui-même*, **[S]** ce que cela *suggère* sur le cerveau, **[B]** l'expérience biologique de validation/réfutation, et le **statut actuel** (établi / suggéré / controversé / jamais étudié).

| Propriété | Statut chez l'humain | [D] sur le modèle | [S] sur le cerveau | [B] validation biologique |
|---|---|---|---|---|
| **Codage distribué** | Établi (Haxby 2001) | gradient de distribution par couche/modalité | la densité du code croît du sensoriel au transmodal | IRMf MVPA + ECoG : décodabilité vs nb d'électrodes par aire |
| **Sous-espaces catégoriels** | Suggéré (IT face space) | orthogonalité/overlap inter-catégories | sous-espaces partiellement orthogonaux, intrication croissante | IRMf RSA cross-catégorie ; ephys IT/PFC |
| **Mixed selectivity (CCGP/SD)** | Établi en PFC (single-unit) ; **jamais cartographié whole-brain humain naturaliste** | SD & CCGP par parcelle | trade-off abstraction×dimension le long du gradient | **ECoG/Utah array** (CCGP applicable directement) ; IRMf haute-rés 7T ; MEG |
| **Géométrie/manifold (power law)** | Établi en souris V1 (Stringer) ; **ouvert chez l'humain cortex associatif** | exposant power-law par région | dimension intrinsèque structurée, variable par hiérarchie | calcium 2P (animal) ; ephys ; IRMf 7T (limité par SNR) |
| **Compositionnalité (additivité)** | Suggéré/controversé | résidu non linéaire multimodal par parcelle | composition non additive concentrée en associatif | IRMf : congruent vs incongruent, super-additivité ; ECoG |
| **Géométrie hyperbolique** | Controversé/émergent | distorsion euclidien vs hyperbolique | sémantique naturaliste mieux décrite en hyperbolique ? | IRMf RSA avec modèles de courbure ; analyse de hiérarchies sémantiques |
| **Intégration multimodale (sous-espace partagé / synergie)** | Établi (STS) corrélationnel ; **causalité & géométrie ouvertes** | synergie causale localisée + sous-espace partagé | hubs supramodaux = sites de synergie, sur le gradient | **TMS/lésion** sur STS/TPJ ; ECoG multisensoriel ; McGurk |
| **Routage/hubs** | Établi (rich club connectome) | têtes-hubs, goulots | hubs d'intégration = goulots de basse dim | connectivité effective (DCM) ; lésions de hubs |

**Cas les plus précieux (jamais étudiés ou controversés ⇒ prédictions nouvelles)** :
- **Mixed selectivity / géométrie d'abstraction cartographiée sur tout le cortex en naturaliste multimodal** : *jamais fait chez l'humain*. TRIBE produit une **carte prédictive** (CCGP, SD par parcelle) → testable par ECoG/7T. **Prédiction nouvelle**, pas un refit (CCGP est une propriété géométrique).
- **Synergie multimodale causale alignée sur le gradient** : la causalité est ouverte ; TRIBE génère une carte de *nécessité d'intégration* → testable par TMS/lésion du STS et par ECoG.

---

## PARTIE IV — Classement des idées

Échelle 1–5. « Publiabilité » = probabilité d'acceptation dans une bonne venue ; « Impact » = portée scientifique si le résultat tient.

| # | Idée | Intérêt neuro | Originalité | Faisabilité | Publiabilité | Impact | **Total /25** |
|---|---|---|---|---|---|---|---|
| **A** | **Géométrie de l'abstraction (CCGP/SD) le long du gradient cortical** *(Hyp.3 + Hyp.4, voir Partie V)* | 5 | 5 | 4 | 4 | 5 | **23** |
| **B** | **Intégration multimodale causale** *(Hyp.7 + Hyp.6 ; = Étude A Dossier 1)* | 5 | 4 | 5 | 4,5 | 4 | **22,5** |
| C | Compositionnalité / additivité multimodale (Hyp.5) | 4 | 4 | 4 | 4 | 4 | 20 |
| D | Sous-espaces catégoriels & évolution (Hyp.2) | 3,5 | 3 | 4 | 3,5 | 3,5 | 17,5 |
| E | Représentations distribuées / gradient (Hyp.1) | 3 | 2,5 | 4 | 3 | 3 | 15,5 |
| F | Géométrie hyperbolique (sous-cas Hyp.4) | 3 | 4 | 2,5 | 2,5 | 3,5 | 15,5 |
| G | Routage/hubs internes (Hyp.6 standalone) | 3 | 3 | 4 | 3 | 2,5 | 15,5 |

**Lecture** : A et B se détachent. A est la plus **originale et à fort impact** (pont single-unit↔whole-brain via une géométrie transférable) ; B est la plus **faisable et robuste** (causalité, déjà mi-amorcée par TRIBE). Idéal : **A en projet phare**, **B en companion/étude 2** (et B fournit la couche causale qui muscle A).

---

## PARTIE V — La question phare (plus forte que les pistes proposées)

### Titre de travail
**« La géométrie de l'abstraction le long de la hiérarchie corticale humaine : ce qu'un encodeur trimodal du cerveau révèle, et comment le tester. »**

### La question (neurosciences d'abord)
Bernardi et al. (2020) ont montré, *au niveau de neurones uniques en PFC/HPC/ACC*, que le cortex réalise un compromis remarquable : représentations **à haute dimension** (shattering dimensionality élevée ⇒ expressivité, lecture flexible) **et simultanément abstraites/factorisées** (CCGP élevée ⇒ généralisation). **Cette géométrie n'a jamais été cartographiée à l'échelle du cortex entier, chez l'humain, en condition naturaliste multimodale** — parce qu'on n'a pas d'enregistrement single-unit whole-brain humain naturaliste. 

**Hypothèse centrale (H0)** : le compromis abstraction×dimension n'est pas propre au PFC ; il varie *systématiquement le long du gradient cortical principal* (Margulies 2016), l'abstraction (CCGP) **et** la dimensionnalité (SD) augmentant du pôle unimodal vers le pôle transmodal — et la **multimodalité** est le moteur de cette montée en abstraction.

### Pourquoi c'est la meilleure contribution
- **Pont d'échelles inédit** : CCGP et SD ont *exactement la même définition* sur les unités d'un modèle et sur une population neuronale ⇒ TRIBE permet de produire une **prédiction whole-brain** dans la *monnaie* des études single-unit, donc **directement testable** par ECoG/Utah array, sans changer d'outil. Cela contourne E2 (CCGP n'est pas un refit trivial du BOLD).
- **Répond à une question ouverte réelle** (Partie I.3/I.5/I.11), pas à une curiosité sur le modèle.
- **Falsifiable et cross-dataset** : prédictions de signe claires, validables OOD et sur Narratives.
- **Double lectorat** : géométrie/abstraction (NeuroAI, NeurIPS/CCN) **et** organisation corticale (Neuron/Nature Neuroscience).

### Hypothèses falsifiables
- **H1** : CCGP(parcelle) croît avec le rang sur le gradient principal (Spearman > 0, significatif). Réfutation : plat ou décroissant.
- **H2** : SD(parcelle) croît aussi ⇒ co-occurrence haute dim + abstraction (le « beurre et l'argent du beurre » à l'échelle corticale). Réfutation : abstraction obtenue *au prix* d'une baisse de SD (anticorrélation).
- **H3** : la montée d'abstraction est **portée par la multimodalité** : CCGP des dichotomies *cross-modales* (généraliser un concept de l'audio à la vidéo) est maximale en transmodal et s'effondre sous modality dropout. Réfutation : CCGP cross-modale indépendante de la région/des modalités.
- **H4** : la carte se **réplique** OOD (films Algonauts, dont muet) et idéalement cross-dataset. Réfutation : non réplication.
- **H5 (causale)** : ablater les unités à forte mixed selectivity/CCGP dégrade *préférentiellement* l'encodage transmodal (vs sensoriel). Réfutation : effet non spécifique.

### Méthodes (résumé ; réutilise les protocoles Partie II.3/II.4 + Étude A Dossier 1)
1. Réentraîner **un** TRIBE reproductible (pas l'ensemble de 1000) + unimodaux de référence.
2. Construire un **design factoriel** de variables naturalistes annotées (présence parole / visage / mouvement / musique / valence / interaction sociale), via détecteurs automatiques + vérification (whisper/transcripts pour parole, détecteurs de visages/scènes pour vidéo) ; équilibrer les cellules.
3. Calculer **CCGP** et **shattering dimensionality** (méthodo Bernardi 2020, avec leurs distributions nulles) pour : P_enc (par modalité), chaque couche de P_fus, **chaque parcelle de P_bold**.
4. Cartographier sur fsaverage5 ; régresser sur gradient principal + réseaux Yeo ; comparer in-distribution vs OOD ; modality dropout pour H3.
5. Couche causale (H5) : ablations ciblées.

### Statistiques & contrôles
- Nulls géométriques de CCGP/SD ; permutations respectant l'autocorrélation BOLD ; FDR sur parcelles ; bootstrap sur runs ; effets aléatoires sur 4 sujets (rapporter par sujet — **ne pas sur-vendre le n=4**).
- Contrôles : équilibrage des conditions ; **corrélation des variables dans les films** (confond majeur — régresser dessus) ; plafond de bruit (CCGP/SD vs fiabilité régionale) ; **modèle nul BOLD permuté** (CCGP/SD doivent s'effondrer) ; contrôle « tête vs encodeurs » (la montée d'abstraction est-elle créée par P_fus ou héritée de P_enc ? — E1).

### Ce que ça démontre / suggère / comment le tester biologiquement
- **[D]** TRIBE réalise (ou non) un gradient CCGP/SD le long de la hiérarchie qu'il prédit.
- **[S]** Le cortex humain organiserait l'abstraction multimodale le long du gradient principal, généralisant le résultat PFC de Bernardi à tout le cortex.
- **[B]** Test direct par **ECoG/Utah arrays** humains (CCGP/SD sur populations, mêmes métriques) lors de visionnage de films ; **7T** haute résolution pour CCGP en IRMf ; **MEG** pour la dynamique temporelle de l'abstraction ; **TMS/lésions** du STS/TPJ pour la nécessité causale de l'intégration (lien étude B).

### Risques
- E1 (la montée d'abstraction pourrait être surtout dans P_enc) — d'où le contrôle tête vs encodeurs, décisif.
- Annotation des variables naturalistes bruitée/corrélée.
- n=4 ; parcellation grossière (1000) plafonne la résolution géométrique.
- CCGP en IRMf est exigeant en SNR (à présenter comme prédiction pour ECoG en priorité).

---

## PARTIE VI — Plan d'exécution recommandé

1. **Socle (commun A & B)** : réentraînement reproductible de TRIBE + unimodaux ; pipeline d'extraction P_enc/P_fus/P_bold ; annotations naturalistes ; infra stats (nulls, FDR, plafond de bruit, gradient/Yeo).
2. **Étude A (phare)** : géométrie d'abstraction (CCGP/SD) le long du gradient — Partie V.
3. **Étude B (companion)** : intégration multimodale **causale** (Étude A du Dossier 1) — fournit la couche causale de H5 et muscle A.
4. **Extensions** : dimension/power-law (Hyp.4), additivité/composition (Hyp.5), hyperbolique (exploratoire).
5. **Validation externe** : OOD + Narratives ; formuler explicitement les prédictions ECoG/7T/TMS.

### Venues cibles
- **Phare A** : NeurIPS / ICLR (+ workshops NeuroAI, UniReps) ; **CCN** (idéal) ; puis **Neuron / Nature Neuroscience** si la validation cross-dataset est solide et le message « gradient d'abstraction » net ; **eLife / Imaging Neuroscience** voie réaliste.
- **Companion B** : CCN + workshop, puis Imaging Neuroscience / NeuroImage / J. Neurosci.

---

## PARTIE VII — Checklist transversale de rigueur (rappel)

1. Toujours préciser **P_enc / P_fus / P_bold** (E1).
2. Privilégier propriétés **émergentes du calcul** + prédictions **OOD/cross-dataset** (E2).
3. Étiqueter **démontré / suggéré / spéculatif** (E3).
4. Outils transférables modèle↔cerveau (CCGP, SD, RSA, participation ratio).
5. Contrôles systématiques : corrélation/co-occurrence des variables, redondance vs synergie (PID), plafond de bruit, modèle nul (BOLD permuté), tête vs encodeurs, dépendance dim↔échantillonnage.
6. Stats adaptées au BOLD : permutations par blocs (autocorrélation), FDR, bootstrap sur runs, n=4 traité honnêtement.
7. Causalité quand possible (ablation, patching) plutôt que corrélation.

---

## Références clés (à re-sourcer en BibTeX — années/venues à vérifier)

**Géométrie/abstraction/dimension** : Kriegeskorte et al. 2008 (RSA) ; **Bernardi et al. 2020 (Cell, geometry of abstraction, CCGP/SD)** ; **Rigotti et al. 2013 (Nature)** ; Fusi, Miller & Rigotti 2016 ; **Stringer et al. 2019 (Nature)** ; Gao & Ganguli 2015 ; Chung, Lee & Sompolinsky 2018 ; Sorscher et al. 2022.
**Sous-espaces/dynamique** : Mante et al. 2013 ; Kaufman et al. 2014 ; Semedo et al. 2019 ; Churchland et al. 2012 ; Stokes et al. 2013 ; Murray et al. 2014, 2017.
**Manifolds** : Gallego et al. 2017/2018/2020 ; Jazayeri & Afraz 2017 ; Chung & Abbott 2021.
**Codage distribué/local** : Haxby et al. 2001 ; Kanwisher 1997 ; Quiroga et al. 2005 ; Yuste 2015 ; Saxena & Cunningham 2019 ; Chang & Tsao 2017.
**Hiérarchie/gradients/multimodal** : Felleman & Van Essen 1991 ; Mesulam 1998 ; Yamins et al. 2014 ; DiCarlo & Cox 2007 ; **Margulies et al. 2016 (PNAS)** ; Huth et al. 2016 ; Hasson et al. 2008 ; Beauchamp 2004 ; Stein & Stanford 2008 ; Ghazanfar & Schroeder 2006 ; van den Heuvel & Sporns 2011.
**Composition/topologie/hyperbolique** : Fodor & Pylyshyn 1988 ; Behrens et al. 2018 ; Whittington et al. 2020 ; Frankland & Greene 2020 ; Giusti et al. 2015 ; Curto 2017 ; Williams & Beer 2010 (PID) ; Luppi et al. 2022.
**Interprétabilité** : Elhage et al. 2021/2022 ; Wang et al. 2022 ; Meng et al. 2022 ; Heimersheim & Nanda 2024 ; Morcos et al. 2018.
**TRIBE & contexte** : d'Ascoli et al. 2025 (arXiv:2507.22229) ; Antonello et al. 2023 (arXiv:2305.11863) ; Nastase et al. 2021 (*Narratives*) ; *Interpreting Brain Responses with Sparse Features from LMs* (arXiv:2606.06857).
