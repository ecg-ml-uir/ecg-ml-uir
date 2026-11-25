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

## Avancement
| Étape | Notebook | Contenu |
|---|---|---|
| 1 | `etape1_exploration.ipynb` | Lecture d'un enregistrement, figures du signal et des annotations (100, 208, 232) |
| 2 | `etape2_classes.ipynb` + `src/data_loader.py` | Classes AAMI, label normal/anormal, comptage, découpage DS1/DS2 |
| 3 | à venir | Prétraitement |

## Structure

```
├── src/                 # modules Python réutilisables (importés par les notebooks)
├── etape*.ipynb         # un notebook par étape
├── outputs/             # figures et résultats
└── requirements.txt
```