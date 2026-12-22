# Prototype 3 : analyse sans annotations (point 4 de l'énoncé, et labels automatiques des points 5-6)

| Étape | Notebook | Contenu |
|---|---|---|
| 11 | `etape11_detection_pics_R.ipynb` | Détection des pics R : Pan-Tompkins (groupe) et NeuroKit2 |
| 12 | `etape12_clustering.ipynb` | Clustering K-means, CAH, DBSCAN des battements détectés |
| 13 | `etape13_pseudo_labels.ipynb` | Pseudo-labels, labels experts contre labels automatiques |
| 14 | `etape14_classification_finale.ipynb` | Cinq modèles + vote + stacking |

Avant d'ouvrir les notebooks : `python run_prototype3.py` depuis la racine du projet (environ 1 h).
Le même pipeline se lance aussi avec `main.py --peaks ... --labels ...` (voir le README principal).
