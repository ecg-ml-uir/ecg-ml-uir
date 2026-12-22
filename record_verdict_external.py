"""Verdict par ECG sur une base externe (INCART), à partir des résultats de --external-dir.

Aucun réglage : le seuil d'alerte est celui choisi sur DS1 (src/record_verdict.py).
Alertes prédites par enregistrement = tp + fp ; anomalies annotées = tp + fn (événements de bout en bout).

    python record_verdict_external.py --results outputs/clinique/incart --feature-set clin44 --data-dir data/incartdb
"""
import argparse
from pathlib import Path

import pandas as pd

from src.record_verdict import ALERT_BY_FEATURE_SET, REFERENCE_PER_HOUR


def duration_s(data_dir, record, default=1800.0):
    try:
        import wfdb
        h = wfdb.rdheader(str(Path(data_dir) / record))
        return h.sig_len / h.fs
    except Exception:
        return default        # les ECG INCART durent 30 minutes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/clinique/incart")
    ap.add_argument("--feature-set", default="clin44")
    ap.add_argument("--data-dir", default="data/incartdb")
    a = ap.parse_args()
    thr = ALERT_BY_FEATURE_SET[a.feature_set]
    d = pd.read_csv(Path(a.results) / "par_enregistrement.csv")
    hours = d.record.map(lambda r: duration_s(a.data_dir, r)) / 3600
    d["abnormal_expert_per_hour"] = (d.tp + d.fn) / hours
    d["abnormal_pred_per_hour"] = (d.tp + d.fp) / hours
    d["reference"] = (d.abnormal_expert_per_hour >= REFERENCE_PER_HOUR).astype(int)
    d["ecg_abnormal_pred"] = (d.abnormal_pred_per_hour >= thr).astype(int)
    y, p = d.reference, d.ecg_abnormal_pred
    s = dict(feature_set=a.feature_set, threshold=thr, records=len(d), abnormal_records=int(y.sum()),
             tp=int(((y == 1) & (p == 1)).sum()), fn=int(((y == 1) & (p == 0)).sum()),
             tn=int(((y == 0) & (p == 0)).sum()), fp=int(((y == 0) & (p == 1)).sum()))
    s.update(sensitivity=s["tp"] / max(s["tp"] + s["fn"], 1), specificity=s["tn"] / max(s["tn"] + s["fp"], 1),
             accuracy=(s["tp"] + s["tn"]) / len(d))
    d[["record", "abnormal_expert_per_hour", "abnormal_pred_per_hour", "reference", "ecg_abnormal_pred"]].to_csv(
        Path(a.results) / "verdict_par_ecg.csv", index=False)
    pd.DataFrame([s]).to_csv(Path(a.results) / "verdict_resume.csv", index=False)
    print(pd.DataFrame([s]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
