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
python main.py --dim-red pca --k 8              :: prototype 2 : PCA à 8 composantes
python main.py --dim-red mi --k 10              :: prototype 2 : 10 features choisies par information mutuelle
python main.py --help                           :: toutes les options
```
Chaque lancement fait une validation croisée par patient sur DS1, puis entraîne sur tout DS1 et teste
une seule fois sur DS2 et sur le test strict (DS2 sans l'enregistrement 202, même patient que le 201).
Les résultats sont écrits dans `outputs/main/` (CSV + options en JSON). Les datasets de chaque configuration
sont gardés en cache dans `outputs/cache/` : la première exécution d'une configuration prend 1 à 3 minutes,
les suivantes quelques secondes.

## Prototype 1 : pipeline supervisé (`prototype1/`)
| Étape | Notebook / script | Module | Contenu |
|---|---|---|---|
| 1 | `prototype1/etape1_exploration.ipynb` | | Lecture d'un enregistrement, figures du signal et des annotations (100, 208, 232) |
| 2 | `prototype1/etape2_classes.ipynb` | `src/data_loader.py` | Classes AAMI, label normal/anormal, comptage, découpage DS1/DS2, identifiant patient |
| 3 | `prototype1/etape3_pretraitement.ipynb` + `.py` | `src/preprocessing.py` | Ligne de base (médianes 200/600 ms), Butterworth 0,5-40 Hz, z-score / min-max, spectre de Welch |
| 4 | `prototype1/etape4_segmentation.ipynb` + `.py` | `src/segmentation.py` | Recalage du pic R (±50 ms), fenêtres -0,25 s / +0,45 s, intervalles RR |
| 5 | `prototype1/etape5_features.ipynb` | `src/features.py` | 37 features par battement (MLII) : RR, statistiques, morphologie QRS, Welch, DWT, STFT, CWT |
| 6 | `prototype1/etape6_dataset.ipynb` | `src/dataset.py` | Tableau DS1 (50 994 battements) et DS2 (49 685), analyse des features sur DS1 |
| 7 | `prototype1/etape7_classification.ipynb` | `src/models.py`, `src/evaluate.py` | 6 modèles, déséquilibre des classes, seuil de décision, test sur DS2 et test strict |
| 8 | `prototype1/etape8_experiences.ipynb` + `main.py` | `src/pipeline.py` | Pipeline argparse, expériences « un paramètre à la fois », réglage, analyse des erreurs |

Rapport et présentation : `prototype1/docs/`. Version figée : tag Git `prototype-1`.

**Résultats (test sur DS2, 22 patients) :** meilleur F1 0,74 (Random Forest), meilleur recall 0,81 (SVM),
plus de 97 % des V détectés ; les S restent difficiles, et environ 90 % des S ratés viennent d'un seul patient (232).
Sur le test strict (21 patients jamais vus), les F1 varient de moins de 0,02.

## Prototype 2 : réduction de dimension (`prototype2/`)
| Étape | Notebook | Module | Contenu |
|---|---|---|---|
| 9 | `prototype2/etape9_pca.ipynb` | `src/reduction.py` | Redondance des features, variance expliquée, sens des composantes, projection 2D, performance selon k, choix de k sur DS1 |
| 10 | `prototype2/etape10_selection.ipynb` | `src/reduction.py` | Sélection ANOVA, information mutuelle, RFE, importance du Random Forest, familles choisies par la physiologie ; comparaison avec la PCA ; évaluation unique sur DS2 et le test strict |

**Résultats :**
- **PCA** : 8 composantes gardent 90 % de la variance et les performances des 37 features, mais elle range
  l'information par variance et non par utilité (le rythme ne pèse que 9 % de la variance).
- **Sélection** : les **4 RR relatifs** seuls, retenus sur DS1, font passer le recall S de XGBoost sur DS2 de 0,33 à 0,81
  (0,92 à 0,94 avec la régression logistique et le SVM), mais ne voient plus les battements de fusion (F).
- Aucune configuration ne gagne partout : le rythme relatif détecte les S, la forme du QRS détecte les V et les F.

## Choix principaux
- **Dérivation MLII** par défaut : seule dérivation présente dans tous les enregistrements.
- **Découpage inter-patient DS1 / DS2** (de Chazal et al., 2004), plus un **test strict** sans l'enregistrement 202.
- **Toutes les décisions sont prises sur DS1** (validation croisée GroupKFold par patient) ; DS2 ne sert qu'au test final.
- **Pondération des classes** pour le déséquilibre (≈ 10 % de battements anormaux).
- **Réduction de dimension dans le pipeline** (après la standardisation), réajustée sur chaque pli : pas de fuite.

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
├── prototype2/          # réduction de dimension : notebooks etape9 et etape10
├── prototype3/          # analyse sans annotations (pics R, clustering, pseudo-labels)
└── requirements.txt
```
Les notebooks se lancent depuis leur dossier (VS Code, kernel `.venv`) : leur première cellule
remet le dossier de travail à la racine du projet.
