# Combien de features ? Révision à partir de la littérature

Remarque de l'encadrant : le choix des 37 features est « à revoir ». On compare ce choix aux articles de référence
sur la classification des battements avec séparation des patients (DS1/DS2 de de Chazal), puis on teste sur DS1
des jeux de variables construits d'après ces articles. **DS2 n'a pas été utilisé.**

## 1. Ce que font les articles de référence

| Article | Variables au départ | Variables retenues | Contenu |
|---|---|---|---|
| de Chazal, O'Dwyer & Reilly, IEEE TBME 2004 | 26 par jeu (environ 50 avec les deux dérivations) | pas de sélection | RR, durées, QRS et onde T échantillonnés |
| Llamedo & Martínez, IEEE TBME 2011 | plusieurs familles, deux dérivations | **8** | RR et ondelettes, validé aussi sur INCART |
| Mar et al., IEEE TBME 2011 | 71 | **8 à 9** | RR précédent/courant/moyen, forme du QRS, pente, ondelette |
| Doquire et al., Comput. Intell. Neurosci. 2011 | 249 | **2 à 6** | RR normalisés, onde T, statistiques d'ordre 2 |
| Mondéjar-Guerra et al., BSPC 2019 | RR, ondelettes (23), HOS (10), LBP (59), morphologie | un SVM par famille | ensemble de classifieurs |
| Lin & Yang, Math. Probl. Eng. 2014 | RR normalisés + ondelettes + prédiction linéaire | — | les RR normalisés améliorent la détection des S |

Constats : on part de beaucoup de variables mais on en garde peu (environ 6 à 10) ; le rythme (RR, surtout
normalisé) et la forme du QRS reviennent partout ; l'onde T est utilisée par de Chazal, Mar et Doquire, mais
absente de nos 37 features ; nos familles Welch, STFT et CWT sont redondantes (47 paires |r| ≥ 0,90).

## 2. Jeux testés (fixés avant les résultats)

Fichier `src/literature_features.py`. Variables ajoutées : onde T (amplitude, latence, aire), RR suivant / RR moyen,
morphologie échantillonnée façon de Chazal (10 points QRS, 9 points T).

| Jeu | Dimension | Inspiration |
|---|---|---|
| reference_37 | 37 | prototype 1 |
| dechazal_24 | 24 | de Chazal 2004 |
| mar_llamedo_8 | 8 | Mar 2011, Llamedo 2011 |
| propose_15 | 15 | synthèse : 4 RR + 4 RR normalisés + 5 QRS + onde T + 1 ondelette |
| propose_14_sans_T | 14 | ablation de l'onde T |
| propose_11_relatif | 11 | sans RR absolus (patient 232) |

## 3. Résultats en validation croisée par patient sur DS1 (5 plis)

Voir `outputs/literature/cv_ds1_jeux.csv`. F1 moyen des plis ± écart-type, et rappels S, V, F (prédictions hors pli).

**XGBoost**

| Jeu | d | F1 moyen | ± plis | Rappel S | Rappel V | Rappel F |
|---|---|---|---|---|---|---|
| reference_37 | 37 | **0,637** | 0,251 | 0,59 | 0,90 | 0,07 |
| propose_14_sans_T | 14 | 0,600 | 0,292 | 0,50 | 0,91 | 0,16 |
| propose_15 | 15 | 0,586 | 0,298 | 0,44 | 0,85 | 0,11 |
| mar_llamedo_8 | 8 | 0,572 | 0,281 | 0,48 | 0,92 | 0,14 |
| propose_11_relatif | 11 | 0,567 | 0,284 | 0,58 | 0,90 | 0,35 |
| dechazal_24 | 24 | 0,520 | 0,264 | 0,48 | 0,93 | 0,10 |

**Régression logistique (modèle de référence de la révision)**

| Jeu | d | F1 moyen | ± plis | Rappel S | Rappel V | Rappel F |
|---|---|---|---|---|---|---|
| propose_15 | 15 | **0,633** | 0,156 | 0,63 | 0,90 | 0,36 |
| propose_14_sans_T | 14 | 0,609 | 0,197 | 0,63 | 0,89 | 0,31 |
| reference_37 | 37 | 0,572 | 0,109 | 0,65 | 0,90 | 0,40 |
| propose_11_relatif | 11 | 0,568 | 0,162 | 0,56 | 0,91 | 0,27 |
| mar_llamedo_8 | 8 | 0,536 | 0,332 | 0,30 | 0,90 | 0,31 |
| dechazal_24 | 24 | 0,453 | 0,310 | 0,36 | 0,89 | 0,48 |

## 4. Lecture

- **Avec XGBoost**, la règle fixée d'avance (garde-fous à 0,05 de la référence sur F1, S, V, F) **garde les 37
  features** : aucun jeu réduit ne passe les garde-fous, surtout à cause du rappel S.
- **Avec la régression logistique**, le jeu de 15 variables issu de la littérature fait **mieux que les 37**
  (F1 moyen 0,633 contre 0,572) avec des rappels S, V, F proches. L'onde T apporte +0,02 de F1 moyen.
- Les écarts entre jeux (0,03 à 0,06) sont du même ordre que la variabilité entre plis (±0,16 à ±0,30) :
  avec 22 patients d'apprentissage, aucun jeu n'est clairement supérieur.
- La reproduction de de Chazal (QRS/T échantillonnés) fonctionne mal chez nous : elle dépend de l'amplitude
  brute, qui varie beaucoup d'un patient à l'autre.

**Conclusion proposée à l'encadrant :** 37 features ne sont pas nécessaires. Un jeu de 15 variables justifié
par la littérature (RR absolus et normalisés, 5 mesures du QRS, amplitude de l'onde T, une ondelette) donne des
performances équivalentes, et meilleures pour un modèle linéaire, avec 2,5 fois moins de variables et sans
redondance. Le choix final dépend du modèle ; il doit être fixé sur DS1 avant le test sur DS2.

## Références

- P. de Chazal, M. O'Dwyer, R. B. Reilly, « Automatic classification of heartbeats using ECG morphology and heartbeat interval features », IEEE TBME 51(7):1196–1206, 2004.
- M. Llamedo, J. P. Martínez, « Heartbeat classification using feature selection driven by database generalization criteria », IEEE TBME 58(3), 2011.
- T. Mar, S. Zaunseder, J. P. Martínez, M. Llamedo, R. Poll, « Optimization of ECG classification by means of feature selection », IEEE TBME 58(8):2168–2177, 2011.
- G. Doquire, G. de Lannoy, D. François, M. Verleysen, « Feature selection for interpatient supervised heart beat classification », Comput. Intell. Neurosci. 2011:643816.
- V. Mondéjar-Guerra et al., « Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers », BSPC 47:41–48, 2019.
- C.-C. Lin, C.-M. Yang, « Heartbeat classification using normalized RR intervals and morphological features », Math. Probl. Eng. 2014:712474.

Reproduire : `python literature_features_experiment.py` (environ 10 minutes ; sorties dans `outputs/literature/`).
