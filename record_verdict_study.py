"""Choix et test du verdict par ECG (normal / anomalies fréquentes).

1. DS1, validation croisée par patient (GroupKFold 5) : prédictions hors pli de chaque battement,
   avec les pics DÉTECTÉS (NeuroKit2), comme en usage réel.
2. Par enregistrement : battements anormaux prédits par heure ; vérité terrain = au moins
   30 battements S/V/F annotés par heure (convention de Lown).
3. Seuil d'alerte choisi sur DS1 seulement (exactitude équilibrée maximale).
4. Modèle réentraîné sur tout DS1, appliqué une seule fois à DS2 ; verdict par enregistrement.

    python record_verdict_study.py --model xgb --feature-set all37
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data_loader import DS2_STRICT, binary_label, load_annotations, load_header, patient_id
from src.record_verdict import REFERENCE_PER_HOUR, choose_alert_threshold, reference_label
from src.unified import feature_names, fit_model, load_split, predict_model

DATA = "data/mitdb"


def record_table(df, pred, data_dir=DATA):
    rows = []
    for rec, idx in df.groupby("record").indices.items():
        rec = str(rec)
        h = load_header(data_dir, rec)
        dur = h["n_samples"] / h["fs"]
        _, sym = load_annotations(data_dir, rec)
        lab = [binary_label(s) for s in sym]
        n_exp = int(sum(1 for x in lab if x == 1))
        n_pred = int(pred[idx].sum())
        rows.append(dict(record=rec, duration_min=dur / 60, beats_classified=len(idx),
                         abnormal_expert=n_exp, abnormal_expert_per_hour=n_exp / (dur / 3600),
                         abnormal_pred=n_pred, abnormal_pred_per_hour=n_pred / (dur / 3600),
                         reference=reference_label(n_exp, dur)))
    return pd.DataFrame(rows)


def record_scores(t, y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    return dict(threshold=t, records=len(y), abnormal_records=int(y.sum()), tp=tp, fn=fn, tn=tn, fp=fp,
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                accuracy=(tp + tn) / len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb")
    ap.add_argument("--feature-set", default="all37")
    ap.add_argument("--peaks", default="nk_neurokit")
    ap.add_argument("--output-dir", default="outputs/verdict")
    a = ap.parse_args()
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    kw = dict(peaks=a.peaks, data_dir=DATA, with_literature=a.feature_set != "all37")
    ds1 = load_split("DS1", **kw)
    cols = feature_names(ds1, a.feature_set, "all")
    X1, y1 = ds1[cols].to_numpy(float), ds1.label.to_numpy()
    groups = ds1.record.astype(str).map(patient_id).to_numpy()
    oof = np.zeros(len(ds1), dtype=int)
    for tr, va in GroupKFold(5).split(X1, y1, groups):
        keep = y1[tr] >= 0
        clf = fit_model(a.model, X1[tr][keep], y1[tr][keep], groups[tr][keep])
        oof[va], _ = predict_model(clf, X1[va])
    t1 = record_table(ds1, oof)
    thr, grid = choose_alert_threshold(t1.abnormal_pred_per_hour, t1.reference)
    t1["ecg_abnormal_pred"] = (t1.abnormal_pred_per_hour >= thr).astype(int)
    t1.to_csv(out / "DS1_hors_pli_par_enregistrement.csv", index=False)
    grid.to_csv(out / "DS1_grille_seuil.csv", index=False)

    keep = y1 >= 0
    clf = fit_model(a.model, X1[keep], y1[keep], groups[keep])
    ds2 = load_split("DS2", **kw)
    p2, _ = predict_model(clf, ds2[cols].to_numpy(float))
    t2 = record_table(ds2, p2)
    t2["ecg_abnormal_pred"] = (t2.abnormal_pred_per_hour >= thr).astype(int)
    t2.to_csv(out / "DS2_par_enregistrement.csv", index=False)
    strict = t2.record.isin(DS2_STRICT)
    summary = pd.DataFrame([
        dict(record_scores(thr, t1.reference.to_numpy(), t1.ecg_abnormal_pred.to_numpy()), protocole="DS1 hors pli (choix du seuil)"),
        dict(record_scores(thr, t2.reference.to_numpy(), t2.ecg_abnormal_pred.to_numpy()), protocole="DS2 (test unique)"),
        dict(record_scores(thr, t2.reference[strict].to_numpy(), t2.ecg_abnormal_pred[strict].to_numpy()), protocole="DS2 strict (sans 202)"),
    ])
    summary.insert(0, "model", a.model); summary.insert(1, "feature_set", a.feature_set)
    summary.to_csv(out / "resume.csv", index=False)
    (out / "seuil.json").write_text(json.dumps(dict(alert_per_hour=thr, reference_per_hour=REFERENCE_PER_HOUR,
                                                    model=a.model, feature_set=a.feature_set, peaks=a.peaks), indent=2))
    print(summary.to_string(index=False))
    print(t2[["record", "abnormal_expert_per_hour", "abnormal_pred_per_hour", "reference", "ecg_abnormal_pred"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
