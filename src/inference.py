"""Inférence hors ligne sur ECG non annoté, et évaluation externe sans réentraînement."""
from fractions import Fraction
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from src.signal_features import detected_features
from src.event_metrics import event_counts, summarize

ARTIFACT_VERSION = 1
TARGET_FS = 360


def save_artifact(path, model, columns, lead, preprocessing, segmentation, feature_set, peaks, threshold, training):
    """Ne sauvegarde pas de signaux ou d'annotations patient dans le fichier."""
    artifact = dict(version=ARTIFACT_VERSION, model=model, columns=list(columns), lead=lead,
                    preprocessing=preprocessing, segmentation=segmentation, feature_set=feature_set,
                    detector="nk_neurokit" if peaks=="annotated" else peaks, training_peaks=peaks,
                    threshold=threshold, training=training, fs=TARGET_FS)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path):
    """Charger UNIQUEMENT des modèles locaux de confiance (Joblib exécute du code)."""
    model = joblib.load(path)
    if model.get("version") != ARTIFACT_VERSION:
        raise ValueError("Version d'artefact non compatible.")
    return model


def resample_signal(signal, fs, target_fs=TARGET_FS):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Fréquence d'échantillonnage positive attendue.")
    x = np.asarray(signal, dtype=float)
    frac = Fraction(float(target_fs)/float(fs)).limit_denominator(10000)
    return resample_poly(x, frac.numerator, frac.denominator, axis=0) if fs != target_fs else x


def select_lead(signals, names, lead):
    """MLII pour MIT-BIH, II pour INCART. Pas d'équivalence arbitraire des secondes pistes."""
    names = [str(n).upper() for n in names]
    for candidate in ("MLII", "II"):
        if candidate in names:
            ix = names.index(candidate)
            break
    else:
        raise ValueError("La dérivation MLII/II requise est absente.")
    if lead != "MLII":
        if len(names) != 2:
            raise ValueError("Les modèles second/both nécessitent deux dérivations comparables à MIT-BIH.")
        idx = [1-ix] if lead=="second" else [ix, 1-ix]
    else:
        idx = [ix]
    arr = np.asarray(signals)[:, idx]
    return arr[:, 0] if len(idx)==1 else arr


def predict_signal(artifact, signal, fs):
    """Uniquement signal et fréquence ; aucune annotation chargée ni attendue."""
    from src.unified import predict_model
    target = artifact["fs"]
    x = resample_signal(signal, fs, target)
    df, raw = detected_features(x, target, artifact["detector"], artifact["preprocessing"],
                                 artifact["segmentation"], artifact["feature_set"]!="all37")
    if df.empty:
        return pd.DataFrame(columns=["sample", "r_peak", "time_s", "prediction", "score"]), raw
    X = df[artifact["columns"]].to_numpy(float)
    p, s = predict_model(artifact["model"], X, artifact["threshold"])
    out = df[["sample", "r_peak"]].copy()
    out["time_s"] = out["sample"]/target
    out["prediction"] = p
    out["score"] = s if s is not None else np.nan
    return out, raw


def predict_record(artifact, record_path, with_verdict=False, alert_per_hour=None):
    """Prédiction par battement ; avec with_verdict=True, renvoie aussi le verdict de l'ECG entier."""
    import wfdb
    r = wfdb.rdrecord(str(record_path))
    signal = select_lead(r.p_signal, r.sig_name, artifact["lead"])
    out, _ = predict_signal(artifact, signal, r.fs)
    if not with_verdict:
        return out
    return out, signal_verdict(artifact, out, len(signal) / r.fs, alert_per_hour)


def signal_verdict(artifact, predictions, duration_s, alert_per_hour=None):
    """Verdict de l'ECG entier à partir des décisions par battement (src/record_verdict.py)."""
    from src.record_verdict import ALERT_BY_FEATURE_SET, ALERT_PER_HOUR, summarize_record
    t = alert_per_hour or ALERT_BY_FEATURE_SET.get(artifact.get("feature_set"), ALERT_PER_HOUR)
    return summarize_record(predictions, duration_s, t)


def assess_record(artifact, record_path):
    """Applique un modèle figé et évalue contre .atr, seulement après prédiction."""
    import wfdb
    from src.rpeak import detection_metrics
    r = wfdb.rdrecord(str(record_path))
    signal = select_lead(r.p_signal, r.sig_name, artifact["lead"])
    pred, raw = predict_signal(artifact, signal, r.fs)
    ann = wfdb.rdann(str(record_path), "atr")
    fs = artifact["fs"]
    samples = np.rint(np.asarray(ann.sample)*fs/r.fs).astype(int)
    c = event_counts(pred["sample"], pred["prediction"], samples, ann.symbol, fs,
                     artifact["segmentation"].get("bbb_abnormal", False))
    # Mesure distincte du détecteur brut, avant exclusion des fenêtres de bord.
    from src.data_loader import BEAT_SYMBOLS
    raw_ref = samples[np.isin(ann.symbol, list(BEAT_SYMBOLS))]
    det = detection_metrics(raw, raw_ref, fs)
    c.update(raw_det_tp=det["tp"], raw_det_fn=det["fn"], raw_det_fp=det["fp"])
    return c


def external_evaluation(artifact, data_dir, output_dir, records=None, jobs=1):
    """Évaluation externe complète, pas d'ajustement, ni de sélection sur INCART."""
    from joblib import Parallel, delayed
    root = Path(data_dir)
    records = records or (root/"RECORDS").read_text().split()
    if not records:
        raise ValueError("Aucun enregistrement externe.")
    counts = Parallel(n_jobs=jobs)(delayed(assess_record)(artifact, root/r) for r in records)
    per = pd.DataFrame([dict(summarize([c]), record=r) for r,c in zip(records,counts)])
    result = summarize(counts)
    agg = pd.DataFrame([dict(result, records=len(records), source=str(root.name),
                             model=artifact["training"]["model"], training=artifact["training"]["training"],
                             detector=artifact["detector"], fs=artifact["fs"])])
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    per.to_csv(dest/"par_enregistrement.csv", index=False)
    agg.to_csv(dest/"resume.csv", index=False)
    from src.patient_summary import patient_summary
    patient_summary(per, root, dest)
    return agg
