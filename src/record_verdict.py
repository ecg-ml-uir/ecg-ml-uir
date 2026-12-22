"""Verdict par ECG : résumer les décisions battement par battement d'un enregistrement entier.

Le modèle classe chaque battement (N = normal, S/V/F = anormal). Pour dire quelque chose de
l'ECG entier, on compte les battements jugés anormaux par heure d'enregistrement.

Convention de référence (vérité terrain d'un enregistrement) : un ECG est « avec anomalies
fréquentes » s'il contient au moins 30 battements anormaux (S, V ou F) par heure, seuil
usuel des extrasystoles « fréquentes » (classification de Lown, grade 2 : plus de 30 par heure).

Le seuil de DÉCISION appliqué aux prédictions (ALERT_PER_HOUR) a été choisi sur DS1 seulement, à
partir des prédictions hors pli (validation croisée par patient, record_verdict_study.py) :
on prend le milieu de l'intervalle des meilleurs seuils : 35 par heure avec 37 variables (20 à 50),
55 par heure avec 44 variables. Il a ensuite été testé une seule fois sur DS2 (docs/CLINIQUE_VERDICT.md).

C'est une alerte de dépistage, pas un diagnostic : un ECG peut être « normal » au sens AAMI
battement par battement et montrer une autre maladie (bloc, ischémie, fibrillation...).
"""
import numpy as np
import pandas as pd

REFERENCE_PER_HOUR = 30.0          # convention clinique (Lown) pour la vérité terrain
ALERT_PER_HOUR = 35.0              # seuil de décision choisi sur DS1 (XGB, 37 variables)
ALERT_BY_FEATURE_SET = {"all37": 35.0, "clin44": 55.0}   # outputs/verdict*/seuil.json

VERDICTS = {
    0: "Aucun battement anormal détecté",
    1: "Battements anormaux isolés (sous le seuil d'alerte)",
    2: "ECG avec anomalies fréquentes : à faire relire par un cardiologue",
}


def summarize_record(predictions, duration_s, alert_per_hour=ALERT_PER_HOUR):
    """predictions : DataFrame avec une colonne 'prediction' (0/1) par battement classé."""
    if duration_s <= 0:
        raise ValueError("Durée d'enregistrement positive attendue.")
    pred = np.asarray(predictions["prediction"], dtype=int)
    n = int(len(pred))
    n_ab = int(pred.sum())
    per_hour = n_ab / (duration_s / 3600.0)
    level = 0 if n_ab == 0 else (2 if per_hour >= alert_per_hour else 1)
    out = dict(duration_min=round(duration_s / 60.0, 1), beats=n, abnormal_beats=n_ab,
               abnormal_share=(n_ab / n) if n else np.nan, abnormal_per_hour=per_hour,
               heart_rate_bpm=(n / (duration_s / 60.0)) if n else np.nan,
               alert_per_hour=alert_per_hour, level=level, verdict=VERDICTS[level],
               ecg_abnormal=int(level == 2))
    if "score" in predictions:
        out["mean_score"] = float(np.nanmean(predictions["score"])) if n else np.nan
    return out


def reference_label(n_abnormal_expert, duration_s, per_hour=REFERENCE_PER_HOUR):
    """Vérité terrain d'un enregistrement à partir des annotations : 1 si anomalies fréquentes."""
    return int(n_abnormal_expert / (duration_s / 3600.0) >= per_hour)


def choose_alert_threshold(per_hour_pred, y_record, grid=None):
    """Seuil d'alerte qui maximise l'exactitude équilibrée sur les enregistrements de DS1.

    À égalité, le milieu de l'intervalle des meilleurs seuils (marge maximale des deux côtés)."""
    from sklearn.metrics import balanced_accuracy_score
    per_hour_pred, y_record = np.asarray(per_hour_pred, float), np.asarray(y_record, int)
    grid = np.arange(10, 1001, 10) if grid is None else np.asarray(grid)
    rows = []
    for t in grid:
        yhat = (per_hour_pred >= t).astype(int)
        rows.append(dict(threshold=float(t), balanced_accuracy=balanced_accuracy_score(y_record, yhat),
                         sensitivity=float(yhat[y_record == 1].mean()) if (y_record == 1).any() else np.nan,
                         specificity=float(1 - yhat[y_record == 0].mean()) if (y_record == 0).any() else np.nan))
    table = pd.DataFrame(rows)
    best = table.balanced_accuracy.max()
    tied = table[table.balanced_accuracy >= best - 1e-12].threshold
    return float((tied.min() + tied.max()) / 2), table
