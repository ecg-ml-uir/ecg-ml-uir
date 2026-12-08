# Classification des battements ECG (MIT-BIH)

Projet intégré de Machine Learning, 4e année Big Data & IA, UIR (2026-2027).

**Encadrant :** Pr. Alaa Zniber

**Groupe :** Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf

## Objectif
Classer chaque battement cardiaque en **normal** ou **anormal** à partir de la base MIT-BIH Arrhythmia,
en trois prototypes : supervisé, réduction de dimension, puis analyse sans annotations.

## Installation
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Dans VS Code : installer l'extension **Jupyter**, ouvrir un notebook, puis **Select Kernel → Python Environments → .venv**.

## Données
Télécharger le ZIP sur https://physionet.org/content/mitdb/1.0.0/ et copier les fichiers
`.hea`, `.dat`, `.atr` directement dans `data/mitdb/`.

## Lancer le pipeline complet
```bat
python main.py                                  :: configuration de référence (XGBoost)
python main.py --model logreg svm rf xgb        :: plusieurs modèles
python main.py --norm minmax --model rf         :: une seule option change
python main.py --pre 0.2 --post 0.4             :: autre fenêtre autour du pic R
python main.py --features rr morpho             :: seulement certaines familles de features
python main.py --lead both                      :: MLII + seconde dérivation
python main.py --min-recall 0.8                 :: seuil choisi sur DS1 avec un recall >= 80 %
python main.py --help                           :: toutes les options
```
Chaque lancement fait une validation croisée par patient sur DS1, puis entraîne sur tout DS1 et teste
une seule fois sur DS2. Les résultats sont écrits dans `outputs/main/` (CSV + options en JSON).
Les datasets de chaque configuration sont gardés en cache dans `outputs/cache/` : la première
exécution d'une configuration prend 1 à 3 minutes, les suivantes quelques secondes.

## Avancement (prototype 1)
| Étape | Notebook / script | Module | Contenu |
|---|---|---|---|
| 1 | `prototype1/etape1_exploration.ipynb` | | Lecture d'un enregistrement, figures du signal et des annotations (100, 208, 232) |
| 2 | `prototype1/etape2_classes.ipynb` | `src/data_loader.py` | Classes AAMI, label normal/anormal, comptage, découpage DS1/DS2 |
| 3 | `prototype1/etape3_pretraitement.ipynb` + `prototype1/etape3_pretraitement.py` | `src/preprocessing.py` | Ligne de base (médianes 200/600 ms), Butterworth 0,5-40 Hz, z-score / min-max, spectre de Welch |
| 4 | `prototype1/etape4_segmentation.ipynb` + `prototype1/etape4_segmentation.py` | `src/segmentation.py` | Recalage du pic R (±50 ms), fenêtres -0,25 s / +0,45 s, intervalles RR |
| 5 | `prototype1/etape5_features.ipynb` | `src/features.py` | 37 features par battement (MLII) : RR, statistiques, morphologie QRS, Welch, DWT, STFT, CWT |
| 6 | `prototype1/etape6_dataset.ipynb` | `src/dataset.py` | Tableau DS1 (50 994 battements) et DS2 (49 685), analyse des features sur DS1 |
| 7 | `prototype1/etape7_classification.ipynb` | `src/models.py`, `src/evaluate.py` | 6 modèles, déséquilibre des classes, seuil de décision, test sur DS2 |
| 8 | `prototype1/etape8_experiences.ipynb` + `main.py` | `src/pipeline.py` | Pipeline argparse, expériences « un paramètre à la fois », réglage, analyse des erreurs |

Les scripts `prototype1/etape3_pretraitement.py` et `prototype1/etape4_segmentation.py` se lancent aussi en ligne de commande
(options avec argparse, voir `python prototype1/etape4_segmentation.py --help`).

## Résultats principaux (test sur DS2, 22 patients jamais vus)
| Modèle | F1 | Recall | Précision | Spécificité | Recall S | Recall V |
|---|---|---|---|---|---|---|
| Dummy (toujours normal) | 0,00 | 0,00 | – | 1,00 | 0,00 | 0,00 |
| Régression logistique | 0,56 | 0,74 | 0,45 | 0,89 | 0,44 | 0,97 |
| SVM RBF | 0,67 | 0,81 | 0,57 | 0,93 | 0,57 | 0,94 |
| Random Forest | 0,74 | 0,68 | 0,81 | 0,98 | 0,25 | 0,97 |
| KNN | 0,67 | 0,62 | 0,72 | 0,97 | 0,21 | 0,87 |
| XGBoost | 0,67 | 0,74 | 0,61 | 0,94 | 0,33 | 0,99 |

- Les **V** sont presque tous détectés ; les **S** sont la classe difficile (forme proche du normal).
- 92 % des S ratés viennent d'un seul patient (232, cœur lent) : sans lui, le recall S de XGBoost passe de 0,33 à 0,79.
- Le rythme (8 features RR) porte l'essentiel de l'information ; les familles fréquentielles sont redondantes.
- La dispersion entre patients (±0,25 de F1 entre plis) est plus grande que l'effet de la plupart des choix techniques.

## Choix principaux
- **Dérivation MLII** par défaut : seule dérivation présente dans tous les enregistrements
  (la seconde est V1, V2, V4 ou V5 selon l'enregistrement).
- **Découpage inter-patient DS1 / DS2** (de Chazal et al., 2004) : aucun patient n'est à la fois en apprentissage et en test.
- **Toutes les décisions sont prises sur DS1** (validation croisée GroupKFold par enregistrement) ; DS2 ne sert qu'au test final.
- **Pondération des classes** pour le déséquilibre (≈ 10 % de battements anormaux).
- Les features fréquentielles et temps-fréquence sont des **proportions d'énergie**, indépendantes de l'amplitude du patient.

## Tests
```bat
python -m pytest tests
```

## Structure
```
├── main.py              # point d'entrée unique (argparse), commun aux prototypes
├── src/                 # modules Python réutilisables, communs aux prototypes
├── tests/               # tests unitaires (python -m pytest tests)
├── data/mitdb/          # fichiers MIT-BIH (non versionnés)
├── outputs/             # figures et résultats de toutes les étapes (datasets et cache non versionnés)
├── prototype1/          # pipeline supervisé : notebooks etape1 à etape8, scripts etape3/etape4
│   └── docs/            # rapport et présentation du prototype 1
├── prototype2/          # réduction de dimension (PCA, sélection de features)
├── prototype3/          # analyse sans annotations (pics R, clustering, pseudo-labels)
└── requirements.txt
```
Les notebooks se lancent depuis leur dossier (VS Code, kernel `.venv`) : leur première cellule
remet le dossier de travail à la racine du projet.
