# Matrix Quantization — From Scratch

Projet pédagogique et expérimental en **C++20** consacré à la quantification numérique des matrices et à l'optimisation du produit matriciel sur CPU.

L'objectif est de comprendre dans quelles conditions une réduction de la précision des données permet effectivement de réduire le coût du calcul, et quel compromis elle impose en matière d'exactitude numérique. Le projet part d'une implémentation matricielle écrite à la main, puis la compare aux primitives GEMM optimisées de [oneDNN](https://github.com/uxlfoundation/oneDNN).

**Résultat principal :** sur un AMD Ryzen 9 7900X3D, le GEMM INT8 de oneDNN avec VNNI est environ **3,77 fois plus rapide** que son équivalent FP32 et **12,57 fois plus rapide** que notre implémentation entière générique. Cependant, le coût de quantification dynamique des deux matrices annule ce gain dans les conditions expérimentales retenues.

> La réduction de l'empreinte mémoire ne garantit pas une accélération du calcul. Les conversions, l'organisation des données et les instructions matérielles effectivement disponibles doivent également être prises en compte.

## 1. Fonctionnalités

- Structure matricielle générique avec stockage contigu, gestion de la mémoire et sémantique de déplacement.
- Multiplication matricielle classique, avec deux ordres de parcours des coefficients : $i,j,k$ et $i,k,j$.
- Quantification uniforme symétrique INT8 et INT16, avec accumulation respectivement en INT32 et INT64.
- Prise en charge des formats flottants FP32, FP64 et FP80 (via le type **long double** sur l'environnement x86-64 étudié).
- Génération de matrices aléatoires uniformes et gaussiennes.
- Intégration de primitives industrielles GEMM FP32 et INT8 via oneDNN.
- Mesure séparée des coûts de quantification, de multiplication entière et de reconstruction.
- Étude expérimentale de l'impact des extensions AVX2, AVX-512 et VNNI.
- Évaluation des erreurs numériques et comparaison reproductible des performances.

Le projet ne cherche pas à concurrencer BLAS ou oneDNN, mais à rendre explicites les mécanismes de représentation et de calcul exploités par ces bibliothèques.

## 2. Compilation et exécution

### Prérequis

Environnement utilisé pour la dernière campagne : Ubuntu 24.04, GCC, C++20, oneDNN 3.1.1, processeur AMD Ryzen 9 7900X3D (Zen 4).

Installation des dépendances sur Ubuntu :

~~~bash
sudo apt install build-essential libdnnl-dev
~~~

Depuis la racine du dépôt :

~~~bash
g++ -std=c++20 -O3 -march=native src/main.cpp -o main -ldnnl
OMP_NUM_THREADS=1 ./main
~~~

L'option -march=native autorise le compilateur à exploiter les capacités du processeur local. Elle peut donc limiter la portabilité du binaire produit. La variable OMP_NUM_THREADS fixe le nombre de threads OpenMP utilisés par oneDNN.

### Reproduire les benchmarks matériels

La compilation reste identique pour toutes les exécutions. Seule la limite d'ISA (*Instruction Set Architecture*) autorisée par oneDNN est modifiée :

~~~bash
# Sélection automatique
env -u ONEDNN_MAX_CPU_ISA -u DNNL_MAX_CPU_ISA \
    OMP_NUM_THREADS=1 ./main | tee Benchmarks/run-auto.txt

# AVX-512 avec VNNI autorisé
OMP_NUM_THREADS=1 ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI \
    ./main | tee Benchmarks/run-vnni.txt

# AVX-512 sans VNNI
OMP_NUM_THREADS=1 ONEDNN_MAX_CPU_ISA=AVX512_CORE \
    ./main | tee Benchmarks/run-no-vnni.txt

# AVX2 au maximum
OMP_NUM_THREADS=1 ONEDNN_MAX_CPU_ISA=AVX2 \
    ./main | tee Benchmarks/run-avx2.txt
~~~

Ces commandes produisent de nouveaux fichiers sans écraser les résultats historiques fournis dans le dépôt. Les plafonds d'ISA s'appliquent uniquement aux noyaux oneDNN, pas au code C++ compilé avec -march=native. La bibliothèque sélectionne les instructions effectivement utilisables sur le matériel.

Pour consulter les informations de dispatch et de parallélisme :

~~~bash
OMP_NUM_THREADS=1 DNNL_VERBOSE=2 ./main
~~~

## 3. Modèle mathématique

### Quantification uniforme symétrique

Soit $A\in\mathbb R^{m\times n}$. Pour un type entier signé de valeur positive maximale $q_{\max}$, on pose

$$
s_A=\frac{\max_{i,j}|A_{ij}|}{q_{\max}}
$$

avec la convention $s_A=1$ si $A=0$.

La matrice quantifiée $Q_A$ est définie coefficient par coefficient par

$$
(Q_A)_{ij}=
\operatorname{clip}_{[-q_{\max},q_{\max}]}
\left(\operatorname{round}\left(\frac{A_{ij}}{s_A}\right)\right).
$$

On reconstruit alors une approximation $\widehat A=s_AQ_A$.

| Format | Domaine de quantification | Stockage par coefficient | Accumulateur |
|---|---:|---:|---|
| INT8 | $[-127,127]$ | 1 octet | INT32 |
| INT16 | $[-32767,32767]$ | 2 octets | INT64 |

Par rapport à FP32, le stockage des coefficients est réduit d'un facteur 4 en INT8 et d'un facteur 2 en INT16, hors facteurs d'échelle et matrices intermédiaires.

### Multiplication matricielle quantifiée

Pour deux matrices compatibles, on obtient

$$
AB\approx(s_AQ_A)(s_BQ_B)
=s_As_B(Q_AQ_B).
$$

Le calcul se décompose donc en trois étapes :

~~~text
 A, B (FP32 / FP64 / FP80)
          |
          v  Quantification
 QA, QB (INT8 / INT16) + sA, sB
          |
          v  Produit matriciel entier
 S = QA QB (INT32 / INT64)
          |
          v  Reconstruction
 C_hat = sA sB S (format flottant initial)
~~~

La matrice entière $S$ est un accumulateur, et non une quantification du produit $AB$ dans le format de stockage initial.

Pour une dimension interne $n$, on a la borne

$$
|S_{ij}|\leq n q_{\max}^2.
$$

En INT8, pour $n=512$, cette borne vaut $8\,258\,048$, très inférieure à $2^{31}-1$. Cela garantit que le produit entier signé et ses sommes partielles tiennent dans un accumulateur INT32, mais ne suffit pas à exclure les saturations introduites par certaines instructions intermédiaires (voir section 7).

### Mesures d'erreur

Si $C$ est le produit flottant de référence, et $\widehat C$ le produit reconstruit :

$$
E_{\max}=\max_{i,j}|C_{ij}-\widehat C_{ij}|,
\qquad
\mathrm{MSE}=\frac{1}{mn}\sum_{i,j}(C_{ij}-\widehat C_{ij})^2,
$$

$$
E_{\mathrm{rel}}=\frac{\|C-\widehat C\|_F}{\|C\|_F}.
$$

## 4. Architecture du programme

L'implémentation est volontairement regroupée dans [src/main.cpp](src/main.cpp), afin de privilégier la lisibilité et la compréhension des primitives.

| Composant | Rôle |
|---|---|
| **Matrix&lt;T&gt;** | Stockage dynamique contigu en ordre *row-major*, accès aux coefficients et gestion de la durée de vie de la mémoire |
| **QMatrix&lt;T,Q&gt;** | Matrice entière quantifiée et facteur d'échelle |
| **quantize_matrix**, **dequantize_matrix** | Conversion entre représentations |
| **matmul&lt;T,Acc&gt;**, **matmul_ikj&lt;T,Acc&gt;** | Produit matriciel générique avec types de stockage et d'accumulation distincts |
| **matmul_gemm** | Produit FP32 via dnnl_sgemm |
| **matmul_gemm_int8** | Produit INT8 × INT8 avec sortie INT32 via dnnl_gemm_s8s8s32 |
| **quantized_matmul** | Orchestration du produit entier et de la reconstruction, indépendamment du noyau choisi |
| **benchmark**, **benchmark_quantization**, **benchmark_precision** | Mesures de performance et de précision |

La multiplication est paramétrable à travers les templates C++. Un même protocole expérimental peut donc comparer un noyau maison et une primitive industrielle sans modifier le modèle de quantification.

### Pourquoi utiliser une primitive INT8 spécialisée ?

Dans le noyau générique, les coefficients sont convertis vers le type d'accumulation avant leur multiplication. Le cas INT8/INT32 n'échappe donc pas aux opérations d'élargissement de la représentation. Supprimer simplement les conversions explicites ne suffit pas, puisque les promotions entières du C++ convertissent elles aussi les opérandes en int sur cette architecture.

VNNI (*Vector Neural Network Instructions*) fournit notamment des instructions telles que VPDPBUSD, qui effectuent des produits d'octets et accumulent les résultats par groupes de quatre directement en INT32. Une correction de décalage permet également de traiter deux opérandes signés à partir d'une primitive UINT8 × INT8.

Ces instructions sont exploitées via oneDNN. Aucun noyau VNNI écrit à la main n'est intégré à la version actuelle.

## 5. Protocole expérimental

La campagne définitive du 14 décembre 2026 utilise :

- des matrices carrées de dimension $512\times512$ ;
- des coefficients suivant une loi normale $\mathcal N(0,1)$, générés initialement en précision étendue puis convertis en FP64 et FP32 ;
- un générateur std::mt19937 de graine fixe 42 ;
- une exécution d'échauffement suivie de onze mesures ;
- un chronométrage via std::chrono::steady_clock et la médiane comme indicateur principal ;
- un seul thread pour oneDNN, et des allocations de résultat incluses dans les temps mesurés.

Un checksum est calculé hors de la zone chronométrée sur les résultats des répétitions. Il rend le calcul observable et constitue un premier contrôle de cohérence, sans remplacer une comparaison coefficient par coefficient.

Deux accélérations sont distinguées :

$$
S_{\mathrm{kernel}}=
\frac{t_{\mathrm{direct}}}{t_{\mathrm{produit\ entier}}},
\qquad
S_{\mathrm{full}}=
\frac{t_{\mathrm{direct}}}{t_{\mathrm{quantification+produit+reconstruction}}}.
$$

Les gains inférieurs à 1 indiquent un ralentissement.

## 6. Résultats

### 6.1. Implémentation générique C++

Temps médians en millisecondes, issus du benchmark à ISA automatique :

| Précision initiale | Produit direct | INT8 seul | INT8 complet | INT16 seul | INT16 complet |
|---|---:|---:|---:|---:|---:|
| FP32 | 6,974 | 5,485 | 7,496 | 9,552 | 12,971 |
| FP64 | 10,963 | 4,262 | 5,520 | 8,817 | 11,352 |
| FP80 | 336,589 | 5,009 | 15,141 | 9,487 | 19,625 |

| Précision initiale | Speedup INT8 complet | Speedup INT16 complet | Erreur relative INT8 | Erreur relative INT16 |
|---|---:|---:|---:|---:|
| FP32 | 0,93× | 0,54× | 1,5522 % | 0,006002 % |
| FP64 | 1,99× | 0,97× | 1,5522 % | 0,006001 % |
| FP80 | **22,23×** | **17,15×** | 1,5522 % | 0,006001 % |

Le passage de FP32 à INT8 n'améliore pas le temps de calcul global dans cette implémentation, tandis que les gains deviennent significatifs pour FP64 et surtout FP80. En FP80, INT16 réduit l'erreur relative d'un facteur d'environ 259 par rapport à INT8 tout en conservant une accélération supérieure à 17.

Ces comparaisons portent sur les noyaux génériques du projet, et non sur des bibliothèques industrielles FP64 ou FP80.

### 6.2. Primitives oneDNN et impact de VNNI

| ISA autorisée dans oneDNN | FP32 (ms) | INT8 seul (ms) | INT8 complet (ms) | Speedup noyau | Speedup complet |
|---|---:|---:|---:|---:|---:|
| AVX2 | 1,816 | 1,033 | 2,390 | 1,76× | 0,76× |
| AVX-512 sans VNNI | 1,643 | 0,845 | 2,196 | 1,94× | 0,75× |
| AVX-512 avec VNNI | 1,644 | **0,436** | 1,797 | **3,77×** | 0,91× |
| Automatique | 1,672 | 0,442 | 1,799 | 3,79× | 0,93× |

L'autorisation de VNNI accélère le GEMM INT8 d'un facteur **1,94** par rapport à AVX-512 sans VNNI, tandis que le temps FP32 reste pratiquement inchangé. Le noyau INT8 oneDNN est également **12,57 fois plus rapide** que le noyau générique INT8 mesuré lors de la même exécution.

La proximité des résultats en mode automatique et avec VNNI autorisé suggère que oneDNN sélectionne déjà un chemin VNNI par défaut. L'expérience de contrôle d'ISA est un indicateur solide de son apport ; elle ne constitue pas un audit des instructions machine exécutées.

### 6.3. Coût de la quantification dynamique

Décomposition du calcul INT8 oneDNN à ISA automatique :

| Étape | Temps médian (ms) | Part estimée |
|---|---:|---:|
| Quantification de $A$ | 0,662 | 37,0 % |
| Quantification de $B$ | 0,665 | 37,1 % |
| GEMM entier | 0,442 | 24,7 % |
| Reconstruction FP32 | 0,023 | 1,3 % |

Environ **74 % du coût estimé provient de la quantification des deux matrices**. La somme des médianes individuelles (1,791 ms) est proche du temps complet effectivement mesuré (1,799 ms), sans être nécessairement additive.

| Scénario | Temps (ms) | Gain par rapport au FP32 oneDNN |
|---|---:|---:|
| Quantification dynamique complète (mesuré) | 1,799 | 0,93× |
| $B$ préquantifiée (estimé) | 1,127 | 1,48× |
| $A$ et $B$ préquantifiées (estimé) | 0,465 | 3,60× |

La préquantification fournit ainsi un cas d'usage pertinent : dans un réseau neuronal, les poids peuvent être quantifiés une seule fois puis réutilisés pour plusieurs calculs. Les deux derniers scénarios sont des estimations, non des mesures directes d'une chaîne d'inférence.

### 6.4. Expérience de multiplication par blocs

Un découpage dyadique en blocs a également été expérimenté au cours du développement. Pour des matrices FP32 de taille $512\times512$, aucune des tailles de blocs testées n'a amélioré le temps par rapport au bloc unique : 42,813 ms pour des blocs de taille 16, 9,809 ms pour des blocs de taille 128 et 6,556 ms sans découpage.

Le noyau par blocs n'a donc pas été retenu. La bonne localité mémoire du parcours $i,k,j$, les coûts de contrôle supplémentaires et la fragmentation des boucles vectorisables constituent des explications possibles, qui n'ont pas fait l'objet d'un profilage spécifique.

## 7. Exactitude arithmétique et dépendance au matériel

Une observation inattendue apparaît dans les résultats INT32, pour des entrées quantifiées issues de la même graine :

| Primitive | Checksum du produit entier |
|---|---:|
| C++ maison | -18 576 701 |
| oneDNN AVX2 | -18 618 809 |
| oneDNN AVX-512 sans VNNI | -18 618 809 |
| oneDNN AVX-512 avec VNNI | -18 576 701 |
| oneDNN, ISA automatique | -18 576 701 |

Les écarts établissent une différence entre les résultats observés, alors même que la borne théorique du produit signé ne permet aucun débordement INT32 dans le noyau générique.

La documentation oneDNN décrit un mécanisme cohérent avec ces observations : certaines primitives sans VNNI utilisent VPMADDUBSW, dont l'addition de deux produits UINT8 × INT8 est effectuée dans un entier signé de 16 bits saturant. Une saturation peut donc intervenir **avant** l'accumulation finale en INT32.

VNNI permet d'éviter cette étape saturante en accumulant directement en INT32, dans les limites de la plage de ce type. L'égalité des checksums avec VNNI est rassurante, mais ne constitue pas une preuve d'égalité coefficient par coefficient. Une comparaison exhaustive et un audit du code machine seraient nécessaires pour établir définitivement le mécanisme dans cette exécution.

Ce phénomène rappelle que la validité mathématique d'une borne sur l'accumulateur final ne suffit pas à garantir l'exactitude de son implémentation matérielle.

## 8. Organisation du dépôt

~~~text
quantization-c/
├── README.md
├── src/
│   └── main.cpp
├── Benchmarks/
│   ├── benchmark-20261214-205314.txt
│   ├── benchmark-avx2.txt
│   ├── benchmark-no-vnni.txt
│   ├── benchmark-vnni.txt
│   └── IF_benchmark.md
├── Rapport-2026-11-20.md
└── Rapport-2026-12-14.md
~~~

### Rapports de développement

- [20 novembre 2026](Rapport-2026-11-20.md) : structures matricielles, quantification symétrique, multiplication générique et premiers résultats.
- [14 décembre 2026](Rapport-2026-12-14.md) : étude complète des performances, intégration de oneDNN, coût des conversions, comparaison des ISA et exactitude arithmétique.

### Données expérimentales

- [ISA automatique](Benchmarks/benchmark-20261214-205314.txt)
- [AVX2](Benchmarks/benchmark-avx2.txt)
- [AVX-512 sans VNNI](Benchmarks/benchmark-no-vnni.txt)
- [AVX-512 avec VNNI](Benchmarks/benchmark-vnni.txt)
- [Benchmark complémentaire sur Intel Core i5-8400](Benchmarks/IF_benchmark.md) : autre environnement et autre graine ; à ne pas assimiler à la comparaison contrôlée des ISA sur Zen 4.

Les données définitives ont été enregistrées dans le [commit 72496f8](https://github.com/Mikiish/quantization-c/commit/72496f8bad77975155a8aff5bc68163df536430b), avant la réorganisation des fichiers.

## 9. Bilan et prolongements

La campagne expérimentale du projet pédagogique est terminée. Elle met en évidence quatre résultats :

1. La quantification réduit l'empreinte mémoire et introduit une erreur numérique mesurable, sans garantir un gain de temps.
2. Les primitives optimisées et les instructions spécialisées jouent un rôle déterminant dans les performances du calcul entier.
3. Le coût des conversions peut annuler les gains du produit matriciel. La préquantification permet potentiellement de les amortir.
4. Le chemin matériel peut modifier l'exactitude du calcul, même lorsque le type d'accumulation final semble suffisant.

Les résultats restent propres aux dimensions, à la distribution des entrées, à la machine et à la version de oneDNN étudiées.

Prolongements possibles, non réalisés dans la version actuelle : validation exhaustive des produits INT32, comparaison avec un DGEMM FP64 industriel, optimisation de la quantification, étude du multithreading et de plusieurs dimensions, noyau VNNI maison, quantification INT4 ou par blocs.

## Références techniques

- [oneDNN — CPU Dispatcher Control](https://uxlfoundation.github.io/oneDNN/v3.1/dev_guide_cpu_dispatcher_control.html)
- [oneDNN — Nuances of int8 Computations](https://uxlfoundation.github.io/oneDNN/v3.1/dev_guide_int8_computations.html)
- [Rapport expérimental complet du 14 décembre 2026](Rapport-2026-12-14.md)
