# Finalisation scientifique et technique — ECG ML

**22 décembre 2026 · UIR · Projet intégré de Machine Learning**

Complément au rapport et à la présentation historiques. Les chiffres ci-dessous proviennent des CSV de `outputs/finalisation/`, calculés sur les ECG publics téléchargés de PhysioNet. Le rapport et les diapositives antérieurs décrivent le travail des prototypes 1–3 ; leur mention « INCART à faire » est désormais historique. Les résultats antérieurs ne sont pas effacés.

## 1. Protocole et modèle externe figé

Les fichiers MIT-BIH 1.0.0 (44 enregistrements sans pacemaker) et INCART 1.0.0 (75 enregistrements, 32 patients selon les en-têtes WFDB) ont été téléchargés depuis PhysioNet. Les modèles ne voient que DS1 pour l'apprentissage ; DS2 strict (sans 202) reste une comparaison historique, déjà consultée dans les versions précédentes. La nouvelle base externe sert uniquement à l'évaluation.

Configuration primaire déclarée avant le test INCART : XGBoost, 37 caractéristiques, dérivation MLII, pics détectés par NeuroKit2 `neurokit`, labels experts N/S/V/F sur les pics appariés, pondération, aucune réduction, seuil de décision du modèle. Cette configuration est motivée par le choix du détecteur et du modèle de décision déjà documenté sur DS1 ; la PCA n'est pas choisie à partir de son meilleur résultat DS2. Imputation, standardisation et apprenant ajustés sur les seuls patients d'entraînement. Les pics sont désormais également recalés par défaut (option `--no-align` disponible). Les résultats de cette finalisation ne remplacent donc pas rétroactivement ceux du prototype 3 historique.

INCART : dérivation II, rééchantillonnage polyphasé de 257 à 360 Hz, positions de référence converties au même axe temporel. Le modèle sérialisé est appliqué sans appel à `fit`, sans réétalonnage et sans optimisation du seuil sur INCART. Les transformations par enregistrement complet impliquent un traitement hors ligne ; le système ne prétend pas fonctionner en temps réel.

Références : [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) ; [St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/).

## 2. Mesures de bout en bout

Appariement bijectif glouton par distance, tolérance ±150 ms. Une alerte positive appariée à S/V/F est un vrai positif. Une anomalie manquée par le détecteur ou le classifieur est un faux négatif. Une alerte sur N ou une alerte non appariée est un faux positif. Les références Q ne sont pas notées comme normales ou anormales. La détection est évaluée séparément ; la métrique événementielle ne définit pas de vrais négatifs pour les événements sans référence, donc on ne calcule pas d'accuracy/spécificité événementielles.

| Protocole, XGBoost / 37 / pics détectés | F1 | Précision | Rappel |
|---|---:|---:|---:|
| CV DS1, prédictions hors pli (battements appariés) | 0,650 | 0,557 | 0,779 |
| DS2 strict, battements appariés | 0,632 | 0,569 | 0,710 |
| DS2 strict, événements complets | 0,617 | 0,549 | 0,704 |
| INCART, événements complets | **0,801** | **0,710** | **0,917** |

F1 moyen des cinq plis DS1 : 0,627 (écart-type 0,238), distinct du F1 OOF calculé sur toutes les prédictions. Sur DS2 strict, 46 anomalies sont manquées à la détection/segmentation et 244 alertes concernent des détections non appariées. Le F1 événementiel est donc inférieur au F1 conditionnel sur battements appariés.

INCART : 175 868 références éligibles N/S/V/F, 20 356 vrais positifs, 8 310 faux positifs (dont 805 alertes non appariées), 1 836 faux négatifs (dont 660 anomalies manquées avant classification). Sensibilité et précision des pics classables : 99,22 % et 98,99 %. Pour les pics bruts du détecteur, 99,24 % et 98,99 %. Rappel S : 86,5 %, V : 92,6 %, F : 62,6 %.

**Incertitude** : bootstrap groupé de 2 000 tirages avec remise des 32 patients (tous leurs ECG restent ensemble), graine 42. IC percentile à 95 % : F1 [0,689 ; 0,883], précision [0,562 ; 0,838], rappel [0,864 ; 0,955]. Variabilité importante ; ne pas interpréter la performance externe supérieure à DS2 strict comme une amélioration intrinsèque du modèle : les bases, la distribution des anomalies et les patients diffèrent.

Sources : `xgb_detectes.csv`, `incart/resume.csv`, `incart/par_enregistrement.csv`, `incart/par_patient.csv`, `incart/bootstrap_patients.csv`.

## 3. Sensibilité des pseudo-labels

Exploration sur DS1 exclusivement : 5 plis GroupKFold ; DBSCAN ajusté dans chaque entraînement, eps = 0,8 / 1 / 1,2 fois le 90e centile de la distance au 20e voisin dans cet espace. Seuil de part du groupe par enregistrement : 5 %, 10 %, 15 %, 20 %, 25 %. Régression logistique pondérée entraînée sur pseudo-labels ; évaluation contre labels experts des patients hors pli. Les métriques de la grille sont descriptives (pas de CV imbriquée supplémentaire pour choisir).

| Facteur eps | 5 % | 10 % | 15 % | 20 % | 25 % |
|---:|---:|---:|---:|---:|---:|
| 0,8 | 0,416 | 0,423 | 0,433 | 0,433 | 0,444 |
| 1,0 | 0,388 | 0,399 | 0,399 | 0,399 | 0,455 |
| 1,2 | 0,370 | 0,391 | 0,391 | 0,391 | 0,391 |

Valeurs : F1 anormal moyen des plis. Le maximum exploratoire (0,455 à eps ×1, seuil 25 %) n'est pas une preuve de supériorité : dispersion 0,246 et différence modeste. La règle historique à 15 % reste le défaut, et `--dominant-share` devient réglable. Cette étude ne change pas le modèle supervisé externe.

Sources : `pseudo_sensibilite_plis.csv`, `pseudo_sensibilite_resume.csv`, `pseudo_sensitivity.py`.

## 4. Pipeline et reproductibilité

- Un seul point d'entrée `main.py` pour les expériences, entraînement, export de modèle, prédiction sans .atr et test externe.
- Les transformations par modèle (PCA/sélection, équilibre, standardisation) s'appliquent dans les plis et dans les ensembles. Les options de signal, familles, seuil, cache et seuil des pseudo-labels sont propagées. Les options incompatibles par définition sont refusées explicitement (littérature lit15 : une dérivation).
- Le cache est isolé selon les fichiers source (chemin, taille, date) et les paramètres ; `--no-cache` est respecté.
- Prétraitement et extraction des pics ne requièrent pas les annotations. L'inférence a été exécutée sur le record MIT-BIH 100, avec uniquement les fichiers .hea et .dat : 2 270 battements classés.
- Démonstrateur Streamlit : CSV de signal en mV, fs renseignée, prédictions/score, tracé, export. Il utilise un modèle de confiance créé localement, jamais un modèle téléversé. Le produit est pédagogique, pas un dispositif médical.
- Le modèle sérialisé, les données brutes et les caches ne sont pas versionnés. Les commandes et versions rendent l'expérience reproductible (voir `requirements-finalisation.txt` et `environnement.json`).

```bash
python -m pip install -r requirements-finalisation.txt
python download_data.py --jobs 6
python -m pytest tests -q
python main.py --peaks nk_neurokit --model xgb --cv 5 --final-test --jobs 5 --save-model outputs/models/xgb_ds1.joblib --output-dir outputs/finalisation --name xgb_detectes
python main.py --model-file outputs/models/xgb_ds1.joblib --external-dir data/incartdb --output-dir outputs/finalisation/incart --jobs 5
python pseudo_sensitivity.py --jobs 2
python main.py --model-file outputs/models/xgb_ds1.joblib --predict-record data/mitdb/100
streamlit run app.py
```

## 5. Points à défendre à l'oral

- La représentation MLII seule a été retenue en comparant les F1 moyens de DS1 : XGBoost 0,637 (MLII), 0,621 (seconde dérivation), 0,605 (deux). Le F1 global OOF peut donner un classement différent : annoncer la règle de choix.
- PCA 36 composantes : réduction numérique modeste, et XGBoost PCA moins bon sur DS1 en moyenne (0,504 vs 0,637). Le meilleur résultat DS2 strict historique (0,764) n'autorise pas de choisir rétroactivement la PCA pour INCART.
- La règle de faible fréquence locale mesure l'atypicité, pas un diagnostic. Les pseudo-labels restent sensiblement moins fiables que les experts.
- La F1 conditionnelle ne pénalise pas toutes les erreurs du détecteur ; présenter les deux évaluations.
- L'intervalle de confiance INCART est calculé par patient, pas par battement. Le nombre de patients externes est 32.
- La classe N est une catégorie AAMI, pas une garantie de santé cardiaque. Les intervalles PR/QT cliniques et l'inférence causale restent des prolongements, pas des résultats obtenus.
