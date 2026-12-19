---
marp: true
theme: default
paginate: true
size: 16:9
---

# ECG Beat Classification
## Prototype 1 — Révision
UIR · 4e année Big Data & IA

Encadrant : Pr. Alaa Zniber

Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf

---

# Protocole
- MIT-BIH : 44 enregistrements après exclusion des enregistrements avec pacemaker.
- DS1 : 50 994 battements, apprentissage et validation groupée en cinq plis.
- DS2 : 49 685 battements, test seulement après gel des configurations. Test strict sans 202, lié à 201.
- DS2 a déjà été consulté historiquement.

---

# Traitement et représentation du signal
- Médianes 200/600 ms, Butterworth 0,5–40 Hz, phase nulle hors ligne.
- Recalage ±50 ms et fenêtre asymétrique −250/+450 ms autour de R.
- RR absolus et relatifs, morphologie QRS, statistiques, Welch, DWT, STFT et CWT.
- 37 caractéristiques de référence, unités et formules dans l'audit.

![Signal brut, ligne de base et signal filtré (record 208)](../../outputs/etape3_signal_208_MLII_median_bandpass_zscore_0.png)

---

# Réduction proposée et stabilité
| Candidat | Dim. | F1 moyen | Écart-type |
| --- | --- | --- | --- |
| reference | 37 | 0.574 | 0.111 |
| sans_dependances | 32 | 0.575 | 0.121 |
| rr_relatifs_qrs | 10 | 0.570 | 0.226 |
| rr_relatifs_qrs_welch | 14 | 0.487 | 0.284 |
| rr_relatifs_qrs_temporel | 12 | 0.533 | 0.204 |

**Choix DS1 : reference, 37 variables.**

La réduction à 32 est une hypothèse argumentée : le choix est donné par la règle.

---

# Comparaison des cinq modèles
| Modèle | F1 moyen | Dispersion | R S | R V | R F |
| --- | --- | --- | --- | --- | --- |
| logreg | 0.574 | 0.111 | 0.654 | 0.899 | 0.403 |
| knn | 0.671 | 0.191 | 0.490 | 0.860 | 0.135 |
| svm | 0.580 | 0.181 | 0.654 | 0.954 | 0.140 |
| rf | 0.591 | 0.351 | 0.477 | 0.890 | 0.130 |
| xgb | 0.637 | 0.251 | 0.592 | 0.899 | 0.072 |

Régression logistique : baseline supervisée. F1 moyen par pli ≠ F1 OOF.

---

# Contribution des familles
| Config. | F1 moyen | R S | R V | R F |
| --- | --- | --- | --- | --- |
| reference | 0.574 | 0.654 | 0.899 | 0.403 |
| sans_rr | 0.405 | 0.374 | 0.869 | 0.531 |
| seul_rr | 0.705 | 0.829 | 0.803 | 0.031 |
| sans_morpho | 0.652 | 0.596 | 0.941 | 0.203 |
| seul_dwt | 0.331 | 0.418 | 0.990 | 0.775 |
| seul_cwt | 0.503 | 0.302 | 0.890 | 0.727 |

Comparer le rappel S/V/F : l'ablation retire un bloc, la sensibilité modifie ses paramètres.

---

# Test final et limites
| Modèle | F1 | Précision | Recall | R S |
| --- | --- | --- | --- | --- |
| logreg | 0.578 | 0.473 | 0.743 | 0.433 |
| knn | 0.665 | 0.720 | 0.617 | 0.193 |
| svm | 0.676 | 0.584 | 0.803 | 0.557 |
| rf | 0.750 | 0.838 | 0.678 | 0.241 |
| xgb | 0.685 | 0.641 | 0.735 | 0.311 |

Test strict, résultats rétrospectifs. Écart-type ≠ significativité. Objectif de validation externe et causalité pour temps réel.
