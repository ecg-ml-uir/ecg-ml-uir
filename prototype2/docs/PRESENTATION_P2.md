---
marp: true
theme: default
paginate: true
size: 16:9
---

# ECG Beat Classification
## Prototype 2 — Révision
PCA et sélection de features

UIR · Pr. Alaa Zniber

---

# Représentation initiale
**Choix DS1 : reference, 37 variables.**

La réduction doit conserver le rythme et la morphologie utiles à la classification.

- Trois ratios d’énergie dans une même famille partagent leur dénominateur : deux déterminent le troisième.
- Comparer F1 moyen, précision, rappels S/V/F et dispersion.
- Choix exclusivement sur DS1. Une dimension proche de 37 signifie un gain de compression marginal.

---

# ACP : variance expliquée
![w:630](../../outputs/revision/p2/variance.png)

Covariance des variables standardisées, valeurs propres et projection. Une variance élevée ne garantit pas l'information discriminante.

---

# Choix de k sur DS1
| Config. | Dim. | F1 moyen | Dispersion | R S | R F |
| --- | --- | --- | --- | --- | --- |
| reference | 37 | 0.574 | 0.111 | 0.654 | 0.403 |
| pca_3 | 3 | 0.531 | 0.307 | 0.393 | 0.452 |
| pca_8 | 8 | 0.557 | 0.196 | 0.435 | 0.331 |
| pca_15 | 15 | 0.504 | 0.203 | 0.458 | 0.418 |
| pca_25 | 25 | 0.532 | 0.171 | 0.498 | 0.362 |
| pca_36 | 36 | 0.572 | 0.110 | 0.649 | 0.401 |

Le rappel des anomalies rares est un garde-fou, pas seulement le F1.

---

# Méthodes de sélection
- ANOVA : séparation des moyennes.
- MI : dépendance avec la classe.
- RFE : élimination récursive.
- RF : réduction d'impureté.
- Physiologie : intervalles RR relatifs et QRS.

Chaque sélecteur est ajusté dans les plis d'apprentissage ; les fréquences de sélection sont enregistrées.

---

# Configurations figées
- complet : variables originales, 37 dimensions
- pca : pca, 36 dimensions
- selection : mi, 36 dimensions
- physiologie : variables originales, 10 dimensions

Les configurations très petites ne sont pas automatiquement préférées. Si une réduction est inadmissible, la qualifier d'exploratoire.

---

# Comparaison DS1 : XGBoost et baseline
| Config. | Modèle | F1 moyen | Disp. | R S | R F |
| --- | --- | --- | --- | --- | --- |
| final_complet | logreg | 0.574 | 0.111 | 0.654 | 0.403 |
| final_complet | xgb | 0.637 | 0.251 | 0.592 | 0.072 |
| final_pca | logreg | 0.572 | 0.110 | 0.649 | 0.401 |
| final_pca | xgb | 0.504 | 0.276 | 0.497 | 0.271 |
| final_selection | logreg | 0.617 | 0.127 | 0.653 | 0.444 |
| final_selection | xgb | 0.662 | 0.228 | 0.621 | 0.075 |
| final_physiologie | logreg | 0.570 | 0.226 | 0.615 | 0.336 |
| final_physiologie | xgb | 0.509 | 0.322 | 0.532 | 0.374 |

Les cinq modèles figurent au tableau complet.

---

# Test final strict
| Config. | Modèle | F1 | Préc. | R S | R F |
| --- | --- | --- | --- | --- | --- |
| complet | logreg | 0.578 | 0.473 | 0.433 | 0.261 |
| complet | xgb | 0.685 | 0.641 | 0.311 | 0.566 |
| pca | logreg | 0.578 | 0.474 | 0.429 | 0.261 |
| pca | xgb | 0.764 | 0.741 | 0.556 | 0.344 |
| selection | logreg | 0.578 | 0.473 | 0.424 | 0.261 |
| selection | xgb | 0.676 | 0.628 | 0.293 | 0.584 |
| physiologie | logreg | 0.710 | 0.600 | 0.813 | 0.186 |
| physiologie | xgb | 0.629 | 0.585 | 0.377 | 0.026 |

Aucun ajustement après DS2. Conclusions limitées aux patients et au protocole étudiés.
