# Rapport de révision — prototypes 1 et 2

UIR, 4e année Big Data & IA. Encadrant : Pr. Alaa Zniber. Groupe : Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf.

## 1. Méthode et périmètre

Objectif : classer les battements normaux (N) et anormaux (S/V/F), en privilégiant la représentation et sa robustesse. La chaîne reste lecture, filtrage, normalisation, segmentation autour de R, extraction, apprentissage et évaluation. Les 37 variables historiques restent un témoin. Les ECG bruts et caches ne sont pas versionnés. Les résultats ci-dessous sont lus des CSV du recalcul ; ceux du dépôt précédent sont explicitement étiquetés historiques.

Cinq modèles : régression logistique (baseline proposée), KNN, SVM RBF (max. 20 000 exemples d'entraînement), RF, XGBoost. GroupKFold à cinq plis par patient sur DS1 ; imputation, standardisation, sélection et équilibrage dans l'entraînement. Les transformations du signal par enregistrement complet sont hors ligne. Test DS2 historique et strict (sans 202, même patient que 201). DS2 a déjà été consulté : aucune revendication de validation prospective indépendante.

## 2. Audit de la représentation

Voir [audit complet](AUDIT_FEATURES.md) et [fiches scientifiques](FICHES_SCIENTIFIQUES.md). La liste des candidats est définie avant les résultats ; l'audit global descriptif ne sert pas à ajuster un sélecteur sur les plis de validation.

Le calcul DS1 détecte 0 variable(s) quasi constante(s) (valeur dominante ≥ 99 %), 47 paires avec |r de Pearson| ≥ 0,90. Les ratios de bandes ont des dépendances algébriques, pas seulement des corrélations.

| feature_a | feature_b | pearson |
| --- | --- | --- |
| rr_prev | rr_prev_mean_ratio | 0.948 |
| rr_next | rr_next_local_ratio | 0.926 |
| lead1_std | lead1_energy | 0.957 |
| lead1_psd_low_ratio | lead1_psd_mid_ratio | -0.949 |
| lead1_psd_low_ratio | lead1_spectral_centroid_hz | -0.959 |
| lead1_psd_low_ratio | lead1_spectral_entropy | -0.956 |
| lead1_psd_low_ratio | lead1_stft_low_ratio | 0.959 |
| lead1_psd_low_ratio | lead1_stft_mid_ratio | -0.954 |
| lead1_psd_low_ratio | lead1_cwt_low_ratio | 0.972 |
| lead1_psd_low_ratio | lead1_cwt_mid_ratio | -0.943 |

Variables dont la médiane varie le plus entre patients relativement à leur IQR global :

| feature | patient_iqr_over_global_iqr | missing_fraction |
| --- | --- | --- |
| rr_local | 1.011 | 0.000 |
| lead1_qrs_falling_slope | 0.982 | 0.000 |
| lead1_mean | 0.961 | 0.000 |
| rr_mean | 0.941 | 0.000 |
| lead1_qrs_half_width_ms | 0.917 | 0.000 |
| lead1_qrs_peak_abs_mv | 0.916 | 0.000 |

Les médianes et IQR explorent la variabilité interpatient sans distinguer définitivement effet patient et composition en classes. Le tableau des distributions par N/S/V/F et la matrice entière figurent dans outputs/revision/p1.

## 3. Choix P1 sur DS1

Garde-fous fixés avant test : F1 moyen et précision/recall S,V,F à moins de 0,05 de la référence. Les candidats à moins de 0,01 du meilleur F1 moyen admissible sont départagés par dispersion puis dimension.

| config | dimension | f1_mean_folds | f1_std_folds | f1 | precision | recall_S | recall_V | recall_F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 37 | 0.574 | 0.111 | 0.512 | 0.374 | 0.654 | 0.899 | 0.403 |
| sans_dependances | 32 | 0.575 | 0.121 | 0.504 | 0.365 | 0.686 | 0.892 | 0.391 |
| rr_relatifs_qrs | 10 | 0.570 | 0.226 | 0.600 | 0.486 | 0.615 | 0.876 | 0.336 |
| rr_relatifs_qrs_welch | 14 | 0.487 | 0.284 | 0.550 | 0.430 | 0.522 | 0.869 | 0.348 |
| rr_relatifs_qrs_temporel | 12 | 0.533 | 0.204 | 0.572 | 0.438 | 0.586 | 0.917 | 0.498 |

Choix P1 gelé : **reference (37 variables)**.

Le candidat sans dépendances permet de tester la réduction à 32 variables. F1 moyen : 0.574 (référence) contre 0.575 (32) ; dispersion : 0.111 contre 0.121. Pour le candidat RR relatifs + QRS, F1 OOF : 0.600, dispersion : 0.226, rappel F : 0.336. La règle de décision est appliquée sans consulter DS2.

## 4. Cinq modèles et stabilité

| model | f1_mean_folds | f1_std_folds | f1_min_folds | f1_max_folds | f1 | precision | recall | recall_S | recall_V | recall_F | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logreg | 0.574 | 0.111 | 0.376 | 0.680 | 0.512 | 0.374 | 0.814 | 0.654 | 0.899 | 0.403 | 2.900 |
| knn | 0.671 | 0.191 | 0.370 | 0.922 | 0.587 | 0.489 | 0.734 | 0.490 | 0.860 | 0.135 | 1.000 |
| svm | 0.580 | 0.181 | 0.336 | 0.842 | 0.509 | 0.366 | 0.833 | 0.654 | 0.954 | 0.140 | 7.100 |
| rf | 0.591 | 0.351 | 0.030 | 0.943 | 0.560 | 0.445 | 0.753 | 0.477 | 0.890 | 0.130 | 54.500 |
| xgb | 0.637 | 0.251 | 0.326 | 0.885 | 0.563 | 0.442 | 0.776 | 0.592 | 0.899 | 0.072 | 8.700 |

Comparaison historique (ancienne exécution Windows) et recalcul Linux sur features complètes : F1 OOF et dispersion des F1 par pli. Les différences d'environnement et de versions doivent être prises en compte ; une légère variation n'établit pas de supériorité.

| model | f1_avant | f1_recalcul | f1_std_folds_avant | f1_std_folds_recalcul |
| --- | --- | --- | --- | --- |
| logreg | 0.512 | 0.512 | 0.111 | 0.111 |
| svm | 0.509 | 0.509 | 0.181 | 0.181 |
| rf | 0.559 | 0.560 | 0.351 | 0.351 |
| knn | 0.587 | 0.587 | 0.191 | 0.191 |
| xgb | 0.574 | 0.563 | 0.250 | 0.251 |

Exemple XGBoost (les CSV détaillent chaque modèle et patient) :

| fold | patients | n_N | n_S | n_V | n_F | f1 | recall | recall_S | recall_V | recall_F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 116 119 207 215 | 8580 | 111 | 927 | 1 | 0.885 | 0.857 | 0.982 | 0.843 | 0.000 |
| 2 | 101 122 209 230 | 9208 | 386 | 2 | 0 | 0.326 | 0.198 | 0.194 | 1.000 | — |
| 3 | 106 109 201 203 | 8162 | 130 | 1200 | 5 | 0.336 | 0.924 | 1.000 | 0.920 | 0.000 |
| 4 | 112 115 124 208 220 | 9560 | 129 | 1039 | 377 | 0.841 | 0.728 | 0.713 | 0.973 | 0.058 |
| 5 | 108 114 118 205 223 | 10338 | 188 | 620 | 31 | 0.796 | 0.797 | 0.814 | 0.819 | 0.258 |

Plis XGBoost les plus difficiles : 2 (F1 0.326; S=386, V=2, F=0), 3 (F1 0.336; S=130, V=1200, F=5) La composition en classes et les patients atypiques sont des explications possibles, pas des preuves causales. Le F1 agrégé est différent de la moyenne non pondérée des plis. Les scores par patient sans anomalie ne renseignent pas sur le rappel/F1 positifs. Des comparaisons appariées par patient (bootstrap exploratoire par groupe) peuvent quantifier l'incertitude ; cinq plis et 22 patients limitent les inférences, notamment pour F. Aucun patient n'est supprimé pour améliorer la dispersion.

## 5. Ablation et sensibilité

Même partition par patient, sauf comparaison explicite StratifiedGroupKFold. Les familles isolées représentent un autre type d'intervention. Les blocs indispensables (lecture, classification, évaluation) ne sont pas retirés. Logreg et XGB servent de sondes linéaire/non linéaire, les cinq modèles sont réservés aux configurations finales. Les essais achevés sont listés ci-dessous ; les expériences absentes doivent être calculées.

| config | type | model | dimension | f1_mean_folds | f1_std_folds | precision | recall_S | recall_V | recall_F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | reference | logreg | 37 | 0.574 | 0.111 | 0.374 | 0.654 | 0.899 | 0.403 |
| reference | reference | xgb | 37 | 0.637 | 0.251 | 0.442 | 0.592 | 0.899 | 0.072 |
| sans_rr | ablation famille | logreg | 29 | 0.405 | 0.170 | 0.273 | 0.374 | 0.869 | 0.531 |
| sans_rr | ablation famille | xgb | 29 | 0.403 | 0.298 | 0.248 | 0.333 | 0.929 | 0.370 |
| seul_rr | famille isolée | logreg | 8 | 0.705 | 0.132 | 0.567 | 0.829 | 0.803 | 0.031 |
| seul_rr | famille isolée | xgb | 8 | 0.653 | 0.188 | 0.570 | 0.754 | 0.704 | 0.024 |
| sans_stats | ablation famille | logreg | 31 | 0.654 | 0.168 | 0.446 | 0.588 | 0.912 | 0.514 |
| sans_stats | ablation famille | xgb | 31 | 0.637 | 0.296 | 0.446 | 0.564 | 0.928 | 0.092 |
| seul_stats | famille isolée | logreg | 6 | 0.416 | 0.204 | 0.264 | 0.383 | 0.890 | 0.493 |
| seul_stats | famille isolée | xgb | 6 | 0.400 | 0.164 | 0.304 | 0.378 | 0.842 | 0.329 |
| sans_morpho | ablation famille | logreg | 31 | 0.652 | 0.155 | 0.434 | 0.596 | 0.941 | 0.203 |
| sans_morpho | ablation famille | xgb | 31 | 0.700 | 0.186 | 0.536 | 0.653 | 0.916 | 0.068 |
| seul_morpho | famille isolée | logreg | 6 | 0.448 | 0.362 | 0.312 | 0.299 | 0.820 | 0.415 |
| seul_morpho | famille isolée | xgb | 6 | 0.280 | 0.205 | 0.193 | 0.282 | 0.833 | 0.502 |
| sans_welch | ablation famille | logreg | 32 | 0.580 | 0.165 | 0.379 | 0.649 | 0.892 | 0.425 |
| sans_welch | ablation famille | xgb | 32 | 0.654 | 0.229 | 0.490 | 0.610 | 0.902 | 0.041 |
| seul_welch | famille isolée | logreg | 5 | 0.424 | 0.282 | 0.364 | 0.267 | 0.841 | 0.534 |
| seul_welch | famille isolée | xgb | 5 | 0.314 | 0.225 | 0.207 | 0.351 | 0.818 | 0.560 |
| sans_dwt | ablation famille | logreg | 33 | 0.600 | 0.143 | 0.375 | 0.729 | 0.902 | 0.411 |
| sans_dwt | ablation famille | xgb | 33 | 0.640 | 0.260 | 0.469 | 0.584 | 0.922 | 0.075 |
| seul_dwt | famille isolée | logreg | 4 | 0.331 | 0.219 | 0.206 | 0.418 | 0.990 | 0.775 |
| seul_dwt | famille isolée | xgb | 4 | 0.343 | 0.144 | 0.235 | 0.449 | 0.770 | 0.459 |
| sans_stft | ablation famille | logreg | 33 | 0.610 | 0.145 | 0.396 | 0.696 | 0.902 | 0.580 |
| sans_stft | ablation famille | xgb | 33 | 0.620 | 0.258 | 0.443 | 0.583 | 0.876 | 0.087 |
| seul_stft | famille isolée | logreg | 4 | 0.408 | 0.264 | 0.314 | 0.229 | 0.883 | 0.437 |
| seul_stft | famille isolée | xgb | 4 | 0.452 | 0.207 | 0.319 | 0.464 | 0.887 | 0.278 |
| sans_cwt | ablation famille | logreg | 33 | 0.544 | 0.097 | 0.368 | 0.604 | 0.884 | 0.365 |
| sans_cwt | ablation famille | xgb | 33 | 0.604 | 0.272 | 0.424 | 0.565 | 0.883 | 0.072 |
| seul_cwt | famille isolée | logreg | 4 | 0.503 | 0.219 | 0.382 | 0.302 | 0.890 | 0.727 |
| seul_cwt | famille isolée | xgb | 4 | 0.556 | 0.222 | 0.369 | 0.451 | 0.893 | 0.495 |
| validation_stratifiee | sensibilité protocole | logreg | 37 | 0.640 | 0.152 | 0.531 | 0.712 | 0.927 | 0.099 |
| validation_stratifiee | sensibilité protocole | xgb | 37 | 0.629 | 0.164 | 0.507 | 0.602 | 0.911 | 0.075 |
| sans_correction | ablation | logreg | 37 | 0.544 | 0.112 | 0.334 | 0.647 | 0.915 | 0.406 |
| sans_correction | ablation | xgb | 37 | 0.655 | 0.247 | 0.475 | 0.607 | 0.881 | 0.063 |
| sans_filtre | ablation | logreg | 37 | 0.558 | 0.132 | 0.356 | 0.610 | 0.915 | 0.336 |
| sans_filtre | ablation | xgb | 37 | 0.624 | 0.315 | 0.459 | 0.540 | 0.937 | 0.060 |
| sans_norm | ablation | logreg | 37 | 0.603 | 0.158 | 0.394 | 0.709 | 0.919 | 0.461 |
| sans_norm | ablation | xgb | 37 | 0.615 | 0.274 | 0.451 | 0.557 | 0.911 | 0.053 |
| sans_recalage | ablation | logreg | 37 | 0.571 | 0.129 | 0.368 | 0.686 | 0.881 | 0.428 |
| sans_recalage | ablation | xgb | 37 | 0.610 | 0.301 | 0.437 | 0.550 | 0.907 | 0.043 |
| passe_haut | sensibilité | logreg | 37 | 0.543 | 0.112 | 0.334 | 0.644 | 0.915 | 0.401 |
| passe_haut | sensibilité | xgb | 37 | 0.633 | 0.277 | 0.454 | 0.584 | 0.885 | 0.080 |
| minmax | sensibilité | logreg | 37 | 0.586 | 0.134 | 0.361 | 0.682 | 0.885 | 0.691 |
| minmax | sensibilité | xgb | 37 | 0.587 | 0.321 | 0.424 | 0.520 | 0.906 | 0.266 |
| fenetre_05 | sensibilité | logreg | 37 | 0.509 | 0.173 | 0.365 | 0.515 | 0.834 | 0.425 |
| fenetre_05 | sensibilité | xgb | 37 | 0.596 | 0.246 | 0.435 | 0.569 | 0.928 | 0.070 |
| fenetre_09 | sensibilité | logreg | 37 | 0.529 | 0.175 | 0.383 | 0.510 | 0.896 | 0.454 |
| fenetre_09 | sensibilité | xgb | 37 | 0.606 | 0.275 | 0.433 | 0.560 | 0.898 | 0.053 |
| seconde | sensibilité | logreg | 37 | 0.558 | 0.180 | 0.434 | 0.492 | 0.898 | 0.693 |
| seconde | sensibilité | xgb | 37 | 0.621 | 0.231 | 0.590 | 0.474 | 0.912 | 0.295 |
| deux_derivations | sensibilité | logreg | 66 | 0.515 | 0.147 | 0.308 | 0.692 | 0.966 | 0.614 |
| deux_derivations | sensibilité | xgb | 66 | 0.605 | 0.292 | 0.463 | 0.554 | 0.906 | 0.169 |
| sans_pondération | sensibilité équilibre | logreg | 37 | 0.481 | 0.255 | 0.441 | 0.332 | 0.821 | 0.121 |
| sans_pondération | sensibilité équilibre | xgb | 37 | 0.591 | 0.306 | 0.473 | 0.524 | 0.849 | 0.056 |
| smote | sensibilité équilibre | logreg | 37 | 0.550 | 0.096 | 0.367 | 0.633 | 0.890 | 0.399 |
| smote | sensibilité équilibre | xgb | 37 | 0.646 | 0.226 | 0.431 | 0.645 | 0.939 | 0.420 |

Rythme seul (logreg) : rappel S 0.829, rappel F 0.031. Comparaison de dispersion GroupKFold / stratifiée : XGB 0.251 / 0.164, logreg 0.111 / 0.152. Rappel F logreg : 0.403 / 0.099. Le détail des sensibilités min-max, SMOTE, filtrage et fenêtre est dans le tableau : ne pas conclure à une différence significative sur le seul écart-type.

## 6. Prototype 2

ACP descriptive : covariance de variables standardisées, vecteurs propres et variance cumulée ; la projection prédictive est refaite sur chaque pli. Voir les CSV variance/loadings/covariance et contributions (coefficients des vecteurs propres au carré). La recherche automatique compare cinq dimensions au plus, adaptées au nombre de features : le choix est optimal relativement à cette grille et ces critères, pas une preuve globale. ANOVA, MI, RFE et importance RF sont supervisées ; la sélection physiologique est fixée avant labels.

| config | dimension | f1_mean_folds | f1_std_folds | precision | recall_S | recall_V | recall_F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 37 | 0.574 | 0.111 | 0.374 | 0.654 | 0.899 | 0.403 |
| pca_3 | 3 | 0.531 | 0.307 | 0.434 | 0.393 | 0.944 | 0.452 |
| pca_8 | 8 | 0.557 | 0.196 | 0.445 | 0.435 | 0.900 | 0.331 |
| pca_15 | 15 | 0.504 | 0.203 | 0.352 | 0.458 | 0.894 | 0.418 |
| pca_25 | 25 | 0.532 | 0.171 | 0.390 | 0.498 | 0.886 | 0.362 |
| pca_36 | 36 | 0.572 | 0.110 | 0.373 | 0.649 | 0.899 | 0.401 |
| anova_3 | 3 | 0.365 | 0.282 | 0.286 | 0.265 | 0.843 | 0.473 |
| anova_8 | 8 | 0.556 | 0.231 | 0.347 | 0.531 | 0.895 | 0.435 |
| anova_15 | 15 | 0.623 | 0.161 | 0.443 | 0.534 | 0.911 | 0.350 |
| anova_25 | 25 | 0.535 | 0.193 | 0.409 | 0.445 | 0.899 | 0.312 |
| anova_36 | 36 | 0.569 | 0.110 | 0.370 | 0.657 | 0.903 | 0.399 |
| mi_3 | 3 | 0.472 | 0.211 | 0.373 | 0.507 | 0.884 | 0.056 |
| mi_8 | 8 | 0.538 | 0.177 | 0.363 | 0.498 | 0.897 | 0.362 |
| mi_15 | 15 | 0.652 | 0.186 | 0.445 | 0.539 | 0.932 | 0.316 |
| mi_25 | 25 | 0.564 | 0.176 | 0.408 | 0.474 | 0.915 | 0.234 |
| mi_36 | 36 | 0.617 | 0.127 | 0.413 | 0.653 | 0.899 | 0.444 |
| rfe_3 | 3 | 0.437 | 0.236 | 0.393 | 0.541 | 0.776 | 0.075 |
| rfe_8 | 8 | 0.580 | 0.202 | 0.424 | 0.546 | 0.877 | 0.295 |
| rfe_15 | 15 | 0.536 | 0.110 | 0.359 | 0.686 | 0.931 | 0.428 |
| rfe_25 | 25 | 0.589 | 0.135 | 0.371 | 0.692 | 0.900 | 0.461 |
| rfe_36 | 36 | 0.573 | 0.111 | 0.374 | 0.651 | 0.897 | 0.401 |
| rf_3 | 3 | 0.580 | 0.105 | 0.450 | 0.587 | 0.877 | 0.060 |
| rf_8 | 8 | 0.561 | 0.189 | 0.423 | 0.413 | 0.945 | 0.338 |
| rf_15 | 15 | 0.580 | 0.157 | 0.397 | 0.521 | 0.921 | 0.261 |
| rf_25 | 25 | 0.548 | 0.167 | 0.367 | 0.648 | 0.884 | 0.268 |
| rf_36 | 36 | 0.537 | 0.101 | 0.346 | 0.621 | 0.877 | 0.386 |
| physiologie | 10 | 0.570 | 0.226 | 0.486 | 0.615 | 0.876 | 0.336 |

Choix gelés : complet : variables originales, k=37, admissibilité=comparaison, pca : pca, k=36, admissibilité=True, selection : mi, k=36, admissibilité=True, physiologie : variables originales, k=10, admissibilité=comparaison

Configurations historiques réévaluées sur DS1 : PCA 25, F1 moyen 0.532, rappel S 0.498; RF 3, F1 moyen 0.580, rappel F 0.060. Ces valeurs doivent être comparées aux garde-fous de la référence, non aux anciens résultats DS2.

La dimension initiale est la référence de comparaison. Une réduction d'une seule variable ou composante n'est qu'un gain dimensionnel marginal ; il faut interpréter les performances et le coût plutôt que revendiquer une forte compression.

| config | model | dimension | f1_mean_folds | f1_std_folds | precision | recall | specificity | balanced_acc | roc_auc | recall_S | recall_V | recall_F | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| final_complet | logreg | 37 | 0.574 | 0.111 | 0.374 | 0.814 | 0.847 | 0.831 | 0.909 | 0.654 | 0.899 | 0.403 | 2.200 |
| final_complet | knn | 37 | 0.671 | 0.191 | 0.489 | 0.734 | 0.914 | 0.824 | 0.875 | 0.490 | 0.860 | 0.135 | 0.800 |
| final_complet | svm | 37 | 0.580 | 0.181 | 0.366 | 0.833 | 0.838 | 0.836 | 0.892 | 0.654 | 0.954 | 0.140 | 6.000 |
| final_complet | rf | 37 | 0.591 | 0.351 | 0.445 | 0.753 | 0.895 | 0.824 | 0.930 | 0.477 | 0.890 | 0.130 | 54.500 |
| final_complet | xgb | 37 | 0.637 | 0.251 | 0.442 | 0.776 | 0.890 | 0.833 | 0.919 | 0.592 | 0.899 | 0.072 | 8.400 |
| final_pca | logreg | 36 | 0.572 | 0.110 | 0.373 | 0.813 | 0.847 | 0.830 | 0.909 | 0.649 | 0.899 | 0.401 | 2.200 |
| final_pca | knn | 36 | 0.671 | 0.191 | 0.489 | 0.734 | 0.914 | 0.824 | 0.875 | 0.490 | 0.860 | 0.135 | 0.800 |
| final_pca | svm | 36 | 0.580 | 0.181 | 0.366 | 0.833 | 0.838 | 0.836 | 0.892 | 0.654 | 0.954 | 0.140 | 5.500 |
| final_pca | rf | 36 | 0.516 | 0.323 | 0.471 | 0.679 | 0.914 | 0.797 | 0.918 | 0.298 | 0.836 | 0.104 | 62.100 |
| final_pca | xgb | 36 | 0.504 | 0.276 | 0.399 | 0.784 | 0.867 | 0.826 | 0.915 | 0.497 | 0.912 | 0.271 | 7.900 |
| final_selection | logreg | 36 | 0.617 | 0.127 | 0.413 | 0.817 | 0.870 | 0.843 | 0.916 | 0.653 | 0.899 | 0.444 | 22.700 |
| final_selection | knn | 36 | 0.674 | 0.191 | 0.490 | 0.752 | 0.912 | 0.832 | 0.879 | 0.492 | 0.875 | 0.215 | 21.800 |
| final_selection | svm | 36 | 0.585 | 0.193 | 0.366 | 0.836 | 0.837 | 0.837 | 0.892 | 0.653 | 0.954 | 0.174 | 14.900 |
| final_selection | rf | 36 | 0.590 | 0.348 | 0.444 | 0.750 | 0.894 | 0.822 | 0.927 | 0.481 | 0.885 | 0.118 | 66.900 |
| final_selection | xgb | 36 | 0.662 | 0.228 | 0.477 | 0.794 | 0.902 | 0.848 | 0.922 | 0.621 | 0.916 | 0.075 | 28.900 |
| final_physiologie | logreg | 10 | 0.570 | 0.226 | 0.486 | 0.784 | 0.907 | 0.846 | 0.903 | 0.615 | 0.876 | 0.336 | 0.500 |
| final_physiologie | knn | 10 | 0.499 | 0.307 | 0.507 | 0.700 | 0.924 | 0.812 | 0.852 | 0.398 | 0.813 | 0.353 | 0.400 |
| final_physiologie | svm | 10 | 0.474 | 0.270 | 0.342 | 0.808 | 0.825 | 0.817 | 0.882 | 0.551 | 0.916 | 0.406 | 7.100 |
| final_physiologie | rf | 10 | 0.545 | 0.315 | 0.490 | 0.714 | 0.917 | 0.815 | 0.908 | 0.499 | 0.814 | 0.287 | 24.200 |
| final_physiologie | xgb | 10 | 0.509 | 0.322 | 0.443 | 0.754 | 0.893 | 0.824 | 0.898 | 0.532 | 0.851 | 0.374 | 3.700 |

## 7. Test final

Les configurations proviennent uniquement de choix DS1 figés. DS2 strict exclut 202. Les nouvelles métriques sont ci-dessous lorsqu'elles sont disponibles ; les scores historiques de DS2 ne sont pas utilisés pour adapter les choix.

| config | split | model | dimension | f1 | precision | recall | specificity | balanced_acc | roc_auc | recall_S | recall_V | recall_F | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| complet | DS2 historique | logreg | 37 | 0.560 | 0.448 | 0.746 | 0.887 | 0.816 | 0.917 | 0.449 | 0.974 | 0.260 | 0.600 |
| complet | DS2 historique | knn | 37 | 0.666 | 0.720 | 0.620 | 0.970 | 0.795 | 0.854 | 0.210 | 0.874 | 0.448 | 0.200 |
| complet | DS2 historique | svm | 37 | 0.669 | 0.572 | 0.805 | 0.926 | 0.865 | 0.939 | 0.569 | 0.939 | 0.809 | 1.300 |
| complet | DS2 historique | rf | 37 | 0.742 | 0.815 | 0.682 | 0.981 | 0.831 | 0.941 | 0.261 | 0.972 | 0.265 | 12.000 |
| complet | DS2 historique | xgb | 37 | 0.670 | 0.612 | 0.738 | 0.942 | 0.840 | 0.932 | 0.330 | 0.992 | 0.564 | 1.900 |
| complet | DS2 strict | logreg | 37 | 0.578 | 0.473 | 0.743 | 0.895 | 0.819 | 0.919 | 0.433 | 0.974 | 0.261 | — |
| complet | DS2 strict | knn | 37 | 0.665 | 0.720 | 0.617 | 0.969 | 0.793 | 0.852 | 0.193 | 0.874 | 0.450 | — |
| complet | DS2 strict | svm | 37 | 0.676 | 0.584 | 0.803 | 0.927 | 0.865 | 0.938 | 0.557 | 0.939 | 0.811 | — |
| complet | DS2 strict | rf | 37 | 0.750 | 0.838 | 0.678 | 0.983 | 0.831 | 0.942 | 0.241 | 0.972 | 0.266 | — |
| complet | DS2 strict | xgb | 37 | 0.685 | 0.641 | 0.735 | 0.948 | 0.842 | 0.933 | 0.311 | 0.992 | 0.566 | — |
| pca | DS2 historique | logreg | 36 | 0.560 | 0.449 | 0.745 | 0.887 | 0.816 | 0.917 | 0.446 | 0.975 | 0.260 | 0.600 |
| pca | DS2 historique | knn | 36 | 0.666 | 0.720 | 0.620 | 0.970 | 0.795 | 0.854 | 0.210 | 0.874 | 0.448 | 0.200 |
| pca | DS2 historique | svm | 36 | 0.669 | 0.572 | 0.805 | 0.926 | 0.865 | 0.939 | 0.569 | 0.939 | 0.809 | 1.400 |
| pca | DS2 historique | rf | 36 | 0.709 | 0.873 | 0.597 | 0.989 | 0.793 | 0.971 | 0.180 | 0.894 | 0.106 | 16.400 |
| pca | DS2 historique | xgb | 36 | 0.760 | 0.732 | 0.790 | 0.964 | 0.877 | 0.960 | 0.566 | 0.972 | 0.343 | 2.200 |
| pca | DS2 strict | logreg | 36 | 0.578 | 0.474 | 0.742 | 0.895 | 0.819 | 0.919 | 0.429 | 0.975 | 0.261 | — |
| pca | DS2 strict | knn | 36 | 0.665 | 0.720 | 0.617 | 0.969 | 0.793 | 0.852 | 0.193 | 0.874 | 0.450 | — |
| pca | DS2 strict | svm | 36 | 0.676 | 0.584 | 0.803 | 0.927 | 0.865 | 0.938 | 0.557 | 0.939 | 0.811 | — |
| pca | DS2 strict | rf | 36 | 0.709 | 0.876 | 0.595 | 0.989 | 0.792 | 0.971 | 0.164 | 0.894 | 0.106 | — |
| pca | DS2 strict | xgb | 36 | 0.764 | 0.741 | 0.789 | 0.965 | 0.877 | 0.959 | 0.556 | 0.972 | 0.344 | — |
| selection | DS2 historique | logreg | 36 | 0.560 | 0.449 | 0.744 | 0.887 | 0.816 | 0.917 | 0.441 | 0.975 | 0.260 | 6.000 |
| selection | DS2 historique | knn | 36 | 0.646 | 0.668 | 0.626 | 0.962 | 0.794 | 0.856 | 0.226 | 0.878 | 0.425 | 5.700 |
| selection | DS2 historique | svm | 36 | 0.649 | 0.538 | 0.816 | 0.914 | 0.865 | 0.941 | 0.581 | 0.946 | 0.845 | 3.300 |
| selection | DS2 historique | rf | 36 | 0.726 | 0.805 | 0.662 | 0.980 | 0.821 | 0.937 | 0.214 | 0.975 | 0.186 | 17.500 |
| selection | DS2 historique | xgb | 36 | 0.660 | 0.599 | 0.735 | 0.939 | 0.837 | 0.928 | 0.313 | 0.994 | 0.582 | 7.500 |
| selection | DS2 strict | logreg | 36 | 0.578 | 0.473 | 0.741 | 0.895 | 0.818 | 0.919 | 0.424 | 0.975 | 0.261 | — |
| selection | DS2 strict | knn | 36 | 0.645 | 0.668 | 0.624 | 0.960 | 0.792 | 0.853 | 0.210 | 0.878 | 0.426 | — |
| selection | DS2 strict | svm | 36 | 0.656 | 0.549 | 0.814 | 0.915 | 0.864 | 0.940 | 0.569 | 0.946 | 0.848 | — |
| selection | DS2 strict | rf | 36 | 0.735 | 0.832 | 0.658 | 0.983 | 0.821 | 0.938 | 0.192 | 0.974 | 0.186 | — |
| selection | DS2 strict | xgb | 36 | 0.676 | 0.628 | 0.732 | 0.945 | 0.838 | 0.929 | 0.293 | 0.994 | 0.584 | — |
| physiologie | DS2 historique | logreg | 10 | 0.691 | 0.572 | 0.872 | 0.920 | 0.896 | 0.936 | 0.819 | 0.985 | 0.186 | 0.200 |
| physiologie | DS2 historique | knn | 10 | 0.617 | 0.666 | 0.575 | 0.964 | 0.770 | 0.842 | 0.106 | 0.909 | 0.026 | 0.100 |
| physiologie | DS2 historique | svm | 10 | 0.639 | 0.534 | 0.795 | 0.914 | 0.855 | 0.948 | 0.702 | 0.939 | 0.049 | 1.700 |
| physiologie | DS2 historique | rf | 10 | 0.660 | 0.734 | 0.601 | 0.973 | 0.787 | 0.952 | 0.171 | 0.917 | 0.010 | 6.400 |
| physiologie | DS2 historique | xgb | 10 | 0.610 | 0.550 | 0.685 | 0.931 | 0.808 | 0.922 | 0.394 | 0.930 | 0.028 | 0.700 |
| physiologie | DS2 strict | logreg | 10 | 0.710 | 0.600 | 0.870 | 0.926 | 0.898 | 0.936 | 0.813 | 0.985 | 0.186 | — |
| physiologie | DS2 strict | knn | 10 | 0.618 | 0.668 | 0.574 | 0.964 | 0.769 | 0.841 | 0.093 | 0.909 | 0.026 | — |
| physiologie | DS2 strict | svm | 10 | 0.669 | 0.578 | 0.793 | 0.926 | 0.860 | 0.952 | 0.692 | 0.938 | 0.049 | — |
| physiologie | DS2 strict | rf | 10 | 0.674 | 0.772 | 0.598 | 0.978 | 0.788 | 0.956 | 0.152 | 0.917 | 0.010 | — |
| physiologie | DS2 strict | xgb | 10 | 0.629 | 0.585 | 0.682 | 0.938 | 0.810 | 0.927 | 0.377 | 0.931 | 0.026 | — |

Avant/après P1 sur DS2 historique (ancienne exécution Windows, nouvelle exécution Linux, configuration complète) :

| model | f1_avant | f1_recalcul | recall_S_avant | recall_S_recalcul |
| --- | --- | --- | --- | --- |
| logreg | 0.560 | 0.560 | 0.447 | 0.449 |
| svm | 0.669 | 0.669 | 0.569 | 0.569 |
| rf | 0.740 | 0.742 | 0.252 | 0.261 |
| knn | 0.666 | 0.666 | 0.210 | 0.210 |
| xgb | 0.678 | 0.670 | 0.348 | 0.330 |

## 8. Changements et limites

| Fichiers | Avant | Maintenant |
|---|---|---|
| src/models.py, main.py | six modèles, référence non apprenante | cinq modèles supervisés, logreg, DS2 opt-in |
| src/evaluate.py | F1 global et écart-type | métriques par pli/patient, groupes constants, sélection par pli |
| src/feature_audit.py, revision.py | choix de familles et dimensions anciens | candidats, audit, phases DS1/DS2 séparées, signature du jeu |
| prototype1/étapes 7–8, prototype2/étapes 9–10 | conclusions dépendantes d'exécutions anciennes | lecture des CSV de la révision sans scores codés en dur |
| docs et outputs | rapports et résultats anciens | documentation révisée, anciens scores identifiés, nouveaux calculs disponibles |

Les tolérances multicritères sont des propositions méthodologiques à valider avec l'encadrant. Les nouveaux chiffres résultent de versions Linux indiquées dans environnement.json et peuvent varier sur d'autres machines. Les calculs de features en millivolts et la normalisation globale sont conservés. Le prototype 3 est préparé scientifiquement et ne prétend pas être implémenté. Les expériences manquantes, si présentes, sont à relancer avec revision.py. Voir [questions pour l'oral](QUESTIONS_ORAL.md).
