# Audit scientifique des 37 caractéristiques — MLII

**Statut :** les 37 restent un témoin. Les décisions sont prises sur DS1 par `revision.py --phase p1` ; les propositions ci-dessous sont des hypothèses, pas des performances mesurées. Les noms sont ceux du code (pour deux dérivations, remplacer lead1 par lead2). N/S/V/F désignent les catégories AAMI, pas des diagnostics. Les P/T ne sont pas ajoutées sans délinéation et validation.

## Notation et protocole

- x[n] : fenêtre normalisée par **enregistrement entier** (non par battement), 252 valeurs à 360 Hz ; u[n] : signal filtré en mV. Les indices QRS sont à ±80 ms ; b est la médiane des deux plages [-180,-120] et [120,180] ms. La fenêtre est **alignée**, pas centrée géométriquement sur R.
- R_i est le repère recalé, r = (R_i−R_(i−1))/fs ; s = (R_(i+1)−R_i)/fs ; l = moyenne des 10 derniers RR disponibles dont r ; m = moyenne de tous les RR de l'enregistrement. Les RR Q restent dans la chronologie, pas dans les exemples labellisés. Les ratios non définis restent NaN. Le protocole est hors ligne : s, m, sosfiltfilt, z-score global et +450 ms utilisent le futur. Une version temps réel doit être causale et être réévaluée.
- P_k : DSP Welch, f_k : fréquence. P = somme des bins entre 0,5 et 40 Hz. Énergie relative d'une bande = somme de P_k dans la bande / P. Delta-f constant s'annule dans le rapport. Les trois bandes sont [0,5;8[, [8;20[, [20;40[ ; à 360 Hz/128 les bins ne tombent pas sur 40. À d'autres fs, harmoniser l'inclusion de la borne avant toute comparaison.
- E_j = somme des carrés des coefficients DWT du niveau j ; E = somme de A4,D4,D3,D2 (D1 exclu). STFT : Q=|Z|², F_t = somme de Q sur 0,5≤f<40 ; CWT : Q=|W|², E_a = moyenne temporelle de Q, F_t = moyenne sur les 16 échelles. Les ratios CWT somment des échelles échantillonnées irrégulièrement, ce n'est pas une intégrale physique de puissance.
- Coût qualitatif par battement : faible (F, O(n) ou O(1)), moyen (M, transformée/FFT), haut (H, plusieurs échelles). Sensibilité bruit/patient qualitative (f/m/h). Ces estimations ne remplacent pas un benchmark ou l'audit empirique.

## Tableau complet

| Nom exact | Définition / formule | Unité | Interprétation N/S/V/F | Redondance / limite | Bruit / patient / coût | Proposition avant CV |
|---|---|---|---|---|---|---|
| rr_prev | r | s | S et V prématurés ; N souvent régulier ; F variable | rythme absolu, dépend fréquence | m/h/F | comparer avec ratios |
| rr_next | s | s | pause après V ; S variable ; N rythme local | futur, dépend fréquence | m/h/F | comparer avec ratios |
| rr_local | l | s | contexte du rythme, S relatif | r inclus ; dépend patient | f/h/F | contexte, candidat relatif sans valeur absolue |
| rr_mean | m | s | contexte global, pas type spécifique | futur ; constant par patient | f/h/F | tester retrait ; risque identité |
| rr_prev_next_ratio | r/s | 1 | prématurité suivie d'une pause, S/V | redondant avec rapports locaux, futur | m/m/F | candidat physiologique |
| rr_prev_local_ratio | r/l | 1 | S prématuré par rapport à son rythme ; V aussi | l inclut r ; pas diagnostic | m/m/F | candidat physiologique |
| rr_next_local_ratio | s/l | 1 | pause V ; distinction N/S/V | futur ; lié à r/s | m/m/F | candidat physiologique hors ligne |
| rr_prev_mean_ratio | r/m | 1 | prématurité relative, S/V | rythme global futur | m/m/F | candidat physiologique hors ligne |
| lead1_mean | somme(x)/n | 1 (z-score) | polarité et niveau local ; V/F différents possibles | ligne de base, orientation | h/h/F | vérifier dispersion et ablation |
| lead1_std | sqrt(moyenne((x−mu)^2)) | 1 | amplitude variable selon QRS ; V/F | énergie dépend aussi de mu | m/h/F | comparer |
| lead1_energy | somme(x²)=n*(std²+mu²) | 1 | amplitude totale, non spécifique | déterministe si n fixe | m/h/F | retrait candidat |
| lead1_skewness | moment 3 standardisé, correction de biais scipy | 1 | asymétrie/polarité V/F vs N | orientation dérivation et bruit | h/h/F | vérifier |
| lead1_kurtosis | moment 4 standardisé−3, correction de biais | 1 | pics fins/rares vs QRS étalé | extrêmes dominants | h/m/F | vérifier |
| lead1_amplitude_entropy | −somme p_j log2 p_j, histogramme 16 classes | bit | dispersion des amplitudes ; N/V/F | histogramme adaptatif perd temps | h/m/F | vérifier |
| lead1_qrs_peak_abs_mv | max abs(u) dans ±80 ms | mV | amplitude QRS, V/F parfois différents | orientation, électrodes, offset | m/h/F | candidat QRS |
| lead1_qrs_peak_to_peak_mv | max(u)−min(u), ±80 ms | mV | excursion QRS | corrélé au pic absolu | m/h/F | candidat QRS |
| lead1_qrs_half_width_ms | 1000*(t_d−t_g), passages sous 0,5 max abs(u−b) autour du sommet | ms | V souvent plus large ; F intermédiaire | **largeur à mi-hauteur de la déflexion dominante**, pas durée QRS clinique ; b potentiellement P/T ; NaN si dépasse ±150 ms | h/m/F | candidat QRS ; valider sur délinéation indépendante |
| lead1_qrs_area_mv_s | trapèzes intégrale abs(u−b), ±80 ms | mV·s | amplitude×étalement V/F | coupe complexes larges ; liée amplitude/largeur | m/h/F | candidat QRS |
| lead1_qrs_rising_slope | max(0,max Δu/Δt) | mV/s | montée rapide N ; V parfois lente | orientation et bruit, coupure 40 Hz | h/h/F | candidat QRS |
| lead1_qrs_falling_slope | max(0,−min Δu/Δt) | mV/s | descente rapide, morphologie | liée pente montante | h/h/F | candidat QRS |
| lead1_psd_low_ratio | somme P_k, 0,5–8 / P | 1 | V large souvent basses fréquences ; N/S proches | résol. 2,8125 Hz, peu de bins | m/m/M | candidat spectral |
| lead1_psd_mid_ratio | somme P_k, 8–20 / P | 1 | énergie QRS intermédiaire | corrélation STFT/CWT | m/m/M | candidat spectral |
| lead1_psd_high_ratio | somme P_k, 20–40 / P | 1 | QRS plus fin/rapide ; V souvent plus lent | 1−low−mid ; atténuation proche coupure | h/m/M | retrait candidat |
| lead1_spectral_centroid_hz | somme f_k P_k/P | Hz | centre fréquentiel, QRS fin vs large | lié aux ratios | m/m/M | candidat spectral |
| lead1_spectral_entropy | −somme (P_k/P)log2(P_k/P)/log2(nb bins) | 1 | dispersion fréquentielle ; bruit aussi | dépend fenêtre et bins | h/m/M | candidat spectral |
| lead1_dwt_a4_ratio | E_A4/E ; 0–11,25 Hz approx | 1 | structure lente, QRS large | chevauche Welch et CWT | m/m/M | tester famille |
| lead1_dwt_d4_ratio | E_D4/E ; 11,25–22,5 Hz approx | 1 | morphologie intermédiaire | chevauche Welch/STFT | m/m/M | tester famille |
| lead1_dwt_d3_ratio | E_D3/E ; 22,5–45 Hz approx | 1 | déflexions rapides | coupure à 40 | h/m/M | tester famille |
| lead1_dwt_d2_ratio | E_D2/E ; 45–90 Hz approx | 1 | résidu rapide plus que physiologie après filtrage | ratios clos ; forte atténuation | h/m/M | retrait candidat |
| lead1_stft_low_ratio | somme Q(f,t), 0,5–8 / somme F_t | 1 | énergie lente moyenne, V/N | Welch low, peu de bins | m/m/M | tester famille |
| lead1_stft_mid_ratio | idem 8–20 Hz | 1 | QRS intermédiaire | Welch mid | m/m/M | tester famille |
| lead1_stft_high_ratio | idem 20–40 Hz | 1 | QRS rapide | ratio clos, Welch high | h/m/M | retrait candidat |
| lead1_stft_temporal_cv | std(F_t)/moy(F_t) | 1 | concentration temporelle de l'activité QRS | seulement 7 fenêtres ; position/signal voisin | h/m/M | candidat temporel |
| lead1_cwt_low_ratio | somme E_a, 3–8 Hz / somme E_a | 1 | activité lente, V large | bords et échelles irrégulières | h/m/H | tester famille |
| lead1_cwt_mid_ratio | idem 8–20 Hz | 1 | activité intermédiaire | Welch/STFT mid | m/m/H | tester famille |
| lead1_cwt_high_ratio | idem 20–40 Hz (40 inclus) | 1 | déflexions rapides | ratio clos, coupure 40 Hz | h/m/H | retrait candidat |
| lead1_cwt_temporal_cv | std(F_t)/moy(F_t) | 1 | variation temporelle multi-échelle, morphologie | bords, corr. STFT CV | h/m/H | candidat temporel |

Les statistiques x sont sans unité en z-score/min-max, en mV pour mean/std si norm=none ; energy en mV² dans ce dernier cas (somme, pas intégrale). S ressemble souvent à N morphologiquement ; aucun indice isolé ne garantit N/S/V/F. DWT à bord symétrique et filtres non idéaux : bandes indicatives, énergie relative de coefficients, pas bandes rectangulaires exactes.

## Données empiriques et critères de décision

`outputs/revision/p1/` contient, après exécution, fractions manquantes, constantes/quasi constantes (≥99 % d'une même valeur), IQR, médianes par patient et IQR des médianes / IQR global, statistiques par classe, matrice Pearson, paires |r|≥0,9, boxplots et comparaison des candidats. Mesures descriptives sur DS1 entière uniquement, non utilisées pour filtrer les données de validation. Chaque candidat est fixé a priori dans `src/feature_audit.py`. Les corrélations ne prouvent ni inutilité ni complémentarité causale ; les ablations contrôlées testent ces hypothèses. Les gains de coût réels exigeraient de ne pas calculer les familles retirées : le cache actuel extrait encore les 37.

## Points à valider avec l'encadrant

Largeur clinique QRS vs proxy à mi-hauteur ; bandes 8/20 Hz heuristiques (pas seuils médicaux) ; robustesse P/T et bruit ; suppression des ratios clos ; choix de la baseline et des tolérances de décision ; extension à un ECG temps réel. Ne pas modifier les seuils après consultation de DS2.
