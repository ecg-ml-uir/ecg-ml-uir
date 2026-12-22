# Classification des battements ECG (MIT-BIH)

Projet intégré de Machine Learning, 4e année Big Data & IA, UIR (2026-2027).

**Encadrant :** Pr. Alaa Zniber

**Groupe :** Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf

## Étape 15 : variables cliniques et verdict par ECG (22 décembre 2026)

- **Modèle final : 37 variables + onde P, intervalle PR, gabarits du patient** (`clin44`, désormais le défaut de `main.py`). Il a été choisi sur DS1 (F1 hors pli 0,650 → 0,697). DS2 strict de bout en bout : F1 0,617 → **0,697**. **INCART** de bout en bout : F1 0,801 → **0,854**, précision 0,710 → 0,790, IC 95 % [0,759 ; 0,920]. Les battements S restent le point faible.
- **Verdict par ECG** : `--predict-record` écrit aussi `verdict.json` (« aucun battement anormal », « battements isolés », « anomalies fréquentes : à faire relire »), et la démo Streamlit l'affiche. Le seuil d'alerte (55 battements anormaux par heure) est choisi sur DS1. Sur DS2, 18 ECG sur 22 sont bien classés : sensibilité 12/14, spécificité 6/8. Sur INCART, 68 ECG sur 75 : sensibilité 58/61, spécificité 10/14.
- Détails, erreurs et limites : **[docs/CLINIQUE_VERDICT.md](docs/CLINIQUE_VERDICT.md)**. Rapport et présentation réunis : `docs/Rapport_Final_ECG.pdf`, `docs/Presentation_Finale_ECG.pdf`.

```bash
python main.py --peaks nk_neurokit --model xgb --feature-set clin44 --cv 5 --final-test --save-model outputs/models/xgb_ds1_clin44.joblib --output-dir outputs/clinique --name detecte_clin44
python main.py --model-file outputs/models/xgb_ds1_clin44.joblib --predict-record data/mitdb/232
python main.py --model-file outputs/models/xgb_ds1_clin44.joblib --external-dir data/incartdb --output-dir outputs/clinique/incart
python record_verdict_study.py --feature-set clin44 --output-dir outputs/verdict_clin44
python record_verdict_external.py --results outputs/clinique/incart --feature-set clin44
```

## Finalisation (22 décembre 2026)

**INCART a été évaluée sur les 75 enregistrements (32 patients)**, sans réentraînement sur la base externe. XGBoost, 37 variables, pics NeuroKit2, labels experts et apprentissage DS1 : F1 événementiel 0,801, précision 0,710, rappel 0,917 ; IC 95 % par bootstrap patient du F1 : [0,689 ; 0,883]. DS2 strict : F1 0,617 de bout en bout (0,632 sur les battements appariés).

La version actuelle corrige le pipeline commun, ajoute l'inférence sans fichier .atr, une étude DS1 de sensibilité des pseudo-labels, une évaluation événementielle et une démo Streamlit. Lisez **[FINALISATION.md](docs/FINALISATION.md)** pour les protocoles et les limites. Les PDF historiques des prototypes décrivent les calculs précédents ; les compléments de finalisation actualisent leurs conclusions.

```bash
python -m pip install -r requirements-finalisation.txt
python download_data.py
python -m pytest tests -q
python main.py --peaks nk_neurokit --model xgb --cv 5 --final-test --jobs 5 --save-model outputs/models/xgb_ds1.joblib --output-dir outputs/finalisation --name xgb_detectes
python main.py --model-file outputs/models/xgb_ds1.joblib --external-dir data/incartdb --output-dir outputs/finalisation/incart --jobs 5
python main.py --model-file outputs/models/xgb_ds1.joblib --predict-record data/mitdb/100
python pseudo_sensitivity.py --jobs 2
streamlit run app.py
```

Les fichiers .hea/.dat suffisent à la prédiction ; les annotations ne sont nécessaires qu'à l'apprentissage expert ou à l'évaluation. Le fichier de modèle Joblib reste local, et doit provenir d'une source de confiance. Le démonstrateur traite des signaux hors ligne, à des fins de recherche, sans usage diagnostique.

## Objectif
Classer chaque battement cardiaque en **normal** ou **anormal** (S, V, F) à partir de la base MIT-BIH
Arrhythmia, chez des patients jamais vus, avec **un seul pipeline réglable** qui réunit les trois prototypes :
supervisé (P1), réduction de dimension (P2) et analyse sans annotations (P3).

```
signal → prétraitement → pics R (annotés | détectés) → fenêtres + variables
       → [réduction de dimension] → labels (experts | clustering) → classifieur → évaluation
```

## Correspondance avec l'énoncé
| Point de l'énoncé | Prototype | Code | Option de `main.py` |
|---|---|---|---|
| 1 · Prétraitement : ligne de base, Butterworth, Min-Max / z-score, segmentation, alignement | P1 | `src/preprocessing.py`, `src/segmentation.py` | `--baseline --filter --low --high --norm --pre --post --no-align` |
| 2 · Variables : QRS, RR, statistiques, énergie, entropie, spectre, STFT, CWT | P1 | `src/features.py` (+ `src/literature_features.py`) | `--features`, `--feature-set` |
| 3 · Réduction de dimension | P2 | `src/reduction.py` | `--dim-red --k` |
| 4 · Analyse non supervisée : pics R (Pan-Tompkins, NeuroKit2), K-means, CAH, DBSCAN, comparaison aux annotations | P3 | `src/rpeak.py`, `src/unsupervised.py` | `--peaks`, `--labels --k-clusters` |
| 5 · Classification : LR, SVM, RF, KNN, XGBoost, ensembling ; labels experts **et**, séparément, labels du clustering | P1 + P3 | `src/models.py`, `src/ensemble.py`, `src/unified.py` | `--model`, `--labels` |
| 6 · Évaluation et comparaison, impact des labels automatiques | P1 + P2 + P3 | `src/evaluate.py`, `run_prototype3.py` | `--cv`, `--final-test` |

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
python main.py                                        :: P1 : pics annotés, labels experts, régression logistique
python main.py --model logreg knn svm rf xgb          :: les cinq modèles
python main.py --model vote stacking                  :: ensembling
python main.py --norm minmax --model rf               :: une seule option change
python main.py --pre 0.2 --post 0.4                   :: autre fenêtre autour du pic R
python main.py --features rr morpho                   :: seulement certaines familles de variables
python main.py --feature-set lit15                    :: 15 variables tirées de la littérature
python main.py --dim-red pca --k 25                   :: P2 : PCA à 25 composantes
python main.py --dim-red mi --k 10                    :: P2 : 10 variables par information mutuelle
python main.py --peaks pan_tompkins                   :: P3 : pics R détectés par notre Pan-Tompkins
python main.py --peaks nk_neurokit --labels dbscan    :: P3 : labels issus du clustering DBSCAN
python main.py --model xgb --final-test               :: test unique sur DS2 après gel des choix
python main.py --help                                 :: toutes les options
```
Par défaut, `main.py` ne consulte que DS1 (validation croisée par patient). `--final-test` autorise DS2.
Les résultats vont dans `outputs/main/`. Le notebook `pipeline_complet.ipynb` montre les trois prototypes
lancés depuis le même programme.

Les expériences complètes du prototype 3 : `python run_prototype3.py` (étapes 11 à 14, environ 1 h).

## Prototype 1 : pipeline supervisé (`prototype1/`)
| Étape | Notebook / script | Module | Contenu |
|---|---|---|---|
| 1 | `etape1_exploration.ipynb` | | Lecture d'un enregistrement, figures du signal et des annotations |
| 2 | `etape2_classes.ipynb` | `src/data_loader.py` | Classes AAMI, label normal/anormal, découpage DS1/DS2, identifiant patient |
| 3 | `etape3_pretraitement.ipynb` + `.py` | `src/preprocessing.py` | Ligne de base (médianes 200/600 ms), Butterworth 0,5-40 Hz, z-score / min-max |
| 4 | `etape4_segmentation.ipynb` + `.py` | `src/segmentation.py` | Recalage du pic R (±50 ms), fenêtres -0,25 s / +0,45 s, intervalles RR |
| 5 | `etape5_features.ipynb` | `src/features.py` | 37 variables par battement : RR, statistiques, QRS, Welch, DWT, STFT, CWT |
| 6 | `etape6_dataset.ipynb` | `src/dataset.py` | Tableaux DS1 et DS2 |
| 7 | `etape7_classification.ipynb` | `src/models.py`, `src/evaluate.py` | 5 modèles, déséquilibre, seuil, test DS2 et test strict |
| 8 | `etape8_experiences.ipynb` + `main.py` | `src/pipeline.py` | Pipeline argparse, expériences un paramètre à la fois, erreurs |

## Prototype 2 : réduction de dimension (`prototype2/`)
| Étape | Notebook | Module | Contenu |
|---|---|---|---|
| 9 | `etape9_pca.ipynb` | `src/reduction.py` | Redondance, variance expliquée, sens des composantes, choix de k sur DS1 |
| 10 | `etape10_selection.ipynb` | `src/reduction.py` | ANOVA, information mutuelle, RFE, Random Forest, familles physiologiques ; comparaison avec la PCA |

## Prototype 3 : sans annotations (`prototype3/`)
| Étape | Notebook | Module | Contenu |
|---|---|---|---|
| 11 | `etape11_detection_pics_R.ipynb` | `src/rpeak.py` | Pan-Tompkins (groupe) et NeuroKit2, appariement à 150 ms, sensibilité et +P |
| 12 | `etape12_clustering.ipynb` | `src/unsupervised.py` | Battements depuis les pics détectés, K-means, CAH, DBSCAN, ARI / NMI / pureté |
| 13 | `etape13_pseudo_labels.ipynb` | `src/unsupervised.py` | Pseudo-labels (rythme dominant), labels experts contre labels automatiques |
| 14 | `etape14_classification_finale.ipynb` | `src/ensemble.py` | 5 modèles + vote + stacking, 37 et 15 variables |

Lancer d'abord `python run_prototype3.py` : les notebooks du prototype 3 lisent ses résultats (`outputs/etape11` à `etape14`).

## Nombre de variables
Les 37 variables restent la référence. La revue de la littérature (`docs/FEATURES_LITTERATURE.md` :
de Chazal 2004, Llamedo & Martínez 2011, Mar et al. 2011, Doquire et al. 2011, Mondéjar-Guerra et al. 2019,
Lin & Yang 2014) montre que les articles gardent en général 6 à 15 variables, surtout rythme et forme du QRS.
Un jeu de 15 variables construit d'après ces articles (`--feature-set lit15`) fait mieux que les 37 avec la
régression logistique, mais pas avec XGBoost, qui reste le modèle de décision : les 37 sont conservées.
À l'étape 15, 7 variables cliniques (onde P, intervalle PR, gabarits du patient) s'ajoutent aux 37 : c'est le modèle final (`clin44`, 44 variables), choisi sur DS1 et confirmé sur INCART.

## Choix principaux
- **Dérivation MLII** : seule dérivation présente dans tous les enregistrements.
- **Découpage inter-patient DS1 / DS2** (de Chazal et al., 2004), plus un **test strict** sans l'enregistrement 202 (même patient que 201).
- **Les choix se font sur DS1** ; DS2 a déjà été consultée dans les versions précédentes, INCART est évaluée par un modèle figé.
- **Pondération des classes** pour le déséquilibre (≈ 10 % de battements anormaux).
- **Prototype 3** : les annotations ne servent qu'à évaluer (appariement ±150 ms) ; le clustering ne voit aucun label.

## Documents
- **`docs/Rapport_Final_ECG.pdf` et `docs/Presentation_Finale_ECG.pdf` : rapport (16 pages) et présentation (20 diapositives) finaux, qui réunissent les trois prototypes, INCART, les variables cliniques et le verdict par ECG**
- `docs/CLINIQUE_VERDICT.md`, `finalisation/etape15_variables_cliniques_verdict.ipynb` : étape 15
- `python figures_presentation.py` : régénère dans `outputs/figures/` les figures du rapport et de la présentation finaux (pipeline, temps / fréquence, patients 233 et 232 classés, verdict sur les vrais ECG 212 et 213). Les autres figures viennent de `prototype1/` (étapes 3-4), `revision.py`, `run_prototype3.py` et `clinique_verdict_figures.py`.
- `docs/Rapport_Projet_ECG.pdf` et `docs/Presentation_Projet_ECG.pdf` : rapport et présentation historiques
- [Rapport de finalisation (PDF)](docs/Rapport_Finalisation_ECG.pdf) et [présentation de finalisation (PDF)](docs/Presentation_Finalisation_ECG.pdf) : compléments avec résultats INCART et limites.
- `python generate_finalisation_docs.py --assemble` : régénère les compléments et assemble les PDF complets localement.
- `docs/REVISION_P1_P2.md`, `docs/AUDIT_FEATURES.md`, `docs/FICHES_SCIENTIFIQUES.md`, `docs/QUESTIONS_ORAL.md`
- `docs/FEATURES_LITTERATURE.md` : nombre de variables et littérature
- `prototype1/docs/`, `prototype2/docs/` : rapports et présentations de chaque prototype

## Recalcul révisé des prototypes 1 et 2
```bat
python revision.py --phase p1
python revision.py --phase blocks
python revision.py --phase p2
python revision.py --phase final
```
Voir `docs/REVISION_P1_P2.md`.

## Tests
```bat
python -m pytest tests
```

## Structure
```
├── main.py                  # point d'entrée unique (argparse) : P1, P2 et P3
├── run_prototype3.py        # expériences complètes du prototype 3 (étapes 11 à 14)
├── pipeline_complet.ipynb   # démonstration du pipeline unique
├── src/                     # modules communs aux trois prototypes
├── tests/                   # tests unitaires
├── data/mitdb/              # fichiers MIT-BIH (non versionnés)
├── outputs/                 # figures et résultats (caches non versionnés)
├── prototype1/              # étapes 1 à 8
├── prototype2/              # étapes 9 et 10
├── prototype3/              # étapes 11 à 14
└── docs/                    # rapports, présentation, documents de révision
```
