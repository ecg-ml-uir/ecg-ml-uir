# Étape 15 : variables cliniques et verdict par ECG

Cette étape répond à deux remarques de l'encadrant :

- **réunion du 17 novembre** : injecter les connaissances du domaine (onde P, intervalle PR) ;
- **question restée ouverte** : le modèle dit, pour chaque battement, N ou S/V/F. Que dit-il d'un ECG entier ?

Le protocole ne change pas. Tous les choix se font sur DS1 (validation croisée par patient, GroupKFold 5). DS2 ne sert qu'au test final.

## 1. Sept variables cliniques (`src/clinical_features.py`)

Ce que le cardiologue regarde sur un battement, mesuré sur le signal filtré en mV :

| Variable | Ce qu'elle mesure | Pourquoi |
|---|---|---|
| `p_amp_mv` | amplitude de l'onde P (fenêtre −240 à −60 ms avant R) | P absente ou inversée : origine non sinusale |
| `p_area_mv_s` | aire de l'onde P | activité auriculaire |
| `pr_ms` | délai sommet de P → pic R (≈ intervalle PR) | PR court : battement S (jonctionnel) ou V |
| `p_template_corr` | ressemblance de l'onde P à l'onde P médiane du patient | P déformée : foyer auriculaire ectopique (S) |
| `qrs_template_corr` | ressemblance du QRS au QRS médian du patient | QRS différent : origine ventriculaire (V) |
| `t_amp_mv` | amplitude de l'onde T | T inversée après un V |
| `t_latency_ms` | délai R → sommet de T (≈ QT) | repolarisation |

Les gabarits sont les médianes de tous les battements du même enregistrement. Ils n'utilisent ni annotation ni label, comme le RR moyen local.

Jeu de variables : `--feature-set clin44` (les 37 + ces 7).

![Variables par classe](../outputs/clinique/variables_cliniques_classes.png)

### Résultats (XGBoost, pics détectés par NeuroKit2, comme en usage réel)

| Protocole | 37 variables | 44 variables (37 + clinique) |
|---|---|---|
| CV DS1, F1 hors pli | 0.650 | **0.697** |
| CV DS1, F1 moyen des 5 plis | 0.627 | **0.640** |
| DS2 strict, battements appariés | 0.632 | **0.714** |
| DS2 strict, événements complets | 0.617 | **0.697** |
| DS2 strict, précision (événements) | 0.549 | **0.700** |
| DS2 strict, rappel S | 0.186 | 0.180 |
| DS2 strict, rappel V | 0.993 | 0.998 |
| DS2 strict, rappel F | 0.819 | 0.674 |

Avec les pics annotés : CV DS1 0.563 → 0.690, DS2 strict 0.685 → 0.726, AUC 0.933 → 0.956.

**Lecture.** Les variables cliniques améliorent nettement la précision : moins de fausses alertes, et le QRS comparé au gabarit du patient isole très bien les V. Le choix a été fait sur DS1 : les deux critères (F1 hors pli et F1 moyen des plis) sont meilleurs avec 44 variables, avant toute ouverture de DS2. Elles **ne règlent pas** les battements S : leur onde P est souvent petite et noyée dans l'onde T précédente sur MLII. La classe F (fusion) baisse un peu, mais elle ne compte que 388 battements dans DS2.

### Confirmation sur INCART (base externe, modèle figé appris sur DS1)

| INCART, de bout en bout (75 ECG, 32 patients) | 37 variables | 44 variables |
|---|---|---|
| F1 | 0.801 | **0.854** |
| Précision | 0.710 | **0.790** |
| Rappel | 0.917 | **0.930** |
| Fausses alertes | 8 310 | **5 497** |
| Rappel S / V / F | 0.865 / 0.926 / 0.626 | 0.856 / **0.940** / 0.630 |
| IC 95 % du F1 (bootstrap par patient) | [0.689 ; 0.883] | **[0.759 ; 0.920]** |

Résultats : `outputs/clinique/incart/`.

**Décision.** `clin44` devient le **modèle final** et le réglage par défaut de `main.py`. Le choix a été fait sur DS1, avant d'ouvrir DS2 et INCART. INCART le confirme, sans avoir servi à le faire. `--feature-set all37` redonne les 37 variables. Avec `--lead both`, le défaut reste `all37`, car les variables cliniques sont définies pour une seule dérivation.

## 2. Verdict par ECG (`src/record_verdict.py`)

Pour un ECG entier, on compte les battements jugés anormaux **par heure** d'enregistrement :

- 0 battement anormal : « Aucun battement anormal détecté » ;
- moins que le seuil d'alerte : « Battements anormaux isolés » ;
- au moins le seuil d'alerte : « ECG avec anomalies fréquentes : à faire relire par un cardiologue ».

**Vérité terrain d'un enregistrement.** Il compte comme « anomalies fréquentes » s'il contient au moins 30 battements S/V/F annotés par heure. C'est le seuil classique des extrasystoles fréquentes (Lown).

**Choix du seuil d'alerte sur DS1 seulement** (`record_verdict_study.py`). On part des prédictions hors pli de la validation croisée par patient, puis on prend l'exactitude équilibrée maximale. À égalité, on garde le milieu de l'intervalle des meilleurs seuils. Résultat : 55 par heure avec 44 variables, 35 par heure avec 37.

| Protocole (44 variables, seuil 55/h) | ECG | Sensibilité | Spécificité | Exactitude |
|---|---|---|---|---|
| DS1, hors pli (choix) | 22 | 16/17 | 5/5 | 0.95 |
| DS2, test unique | 22 | 12/14 = 0.86 | 6/8 = 0.75 | 0.82 |
| DS2 strict (sans 202) | 21 | 11/13 = 0.85 | 6/8 = 0.75 | 0.81 |

Avec 37 variables (seuil 35/h), DS2 donne une sensibilité de 13/14 mais une spécificité de 4/8 : deux fausses alertes de plus.

**INCART** (seuil 55/h inchangé, `python record_verdict_external.py`) : **68 ECG sur 75** bien jugés, sensibilité 58/61 (0.95), spécificité 10/14 (0.71). Avec 37 variables : 60/61 et 4/14.

![Verdict par ECG](../outputs/clinique/verdict_par_ecg.png)

**Erreurs sur DS2 :**

- **113 et 231** : fausses alertes. 113 a un rythme sinusal très irrégulier. 231 a un bloc 2:1 avec bloc de branche. Les deux trompent les variables RR.
- **100** : 33 battements S, soit 68 par heure. Ils ressemblent beaucoup aux normaux et le modèle en trouve 36 par heure, sous le seuil.
- **234** : battements jonctionnels (classe S) presque identiques aux normaux.

Ces quatre erreurs viennent de la classe S, déjà le point faible battement par battement.

**Usage :**

```bash
python main.py --peaks nk_neurokit --model xgb --cv 0 --save-model outputs/models/xgb_ds1_clin44.joblib   # clin44 par défaut
python main.py --model-file outputs/models/xgb_ds1_clin44.joblib --external-dir data/incartdb --output-dir outputs/clinique/incart --jobs 4
python record_verdict_external.py --results outputs/clinique/incart --feature-set clin44
python main.py --model-file outputs/models/xgb_ds1_clin44.joblib --predict-record data/mitdb/232
# -> outputs/predictions.csv (par battement) + outputs/verdict.json (ECG entier)
streamlit run app.py   # le verdict s'affiche en haut de la page
```

C'est **une alerte de dépistage, pas un diagnostic**. Un ECG « sans anomalie fréquente » au sens AAMI peut montrer d'autres maladies (fibrillation, bloc, ischémie) que ce projet ne cherche pas. Sur un enregistrement court (moins de 10 minutes), le taux par heure est peu fiable.

## Reproduire

```bash
python main.py --peaks nk_neurokit --model xgb --feature-set all37  --cv 5 --final-test --output-dir outputs/clinique --name detecte_all37
python main.py --peaks nk_neurokit --model xgb --feature-set clin44 --cv 5 --final-test --output-dir outputs/clinique --name detecte_clin44
python record_verdict_study.py --feature-set clin44 --output-dir outputs/verdict_clin44
python record_verdict_study.py --feature-set all37  --output-dir outputs/verdict
python clinique_verdict_figures.py
pytest -q
```
