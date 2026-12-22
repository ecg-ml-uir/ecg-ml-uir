"""Pipeline réglable commun aux trois prototypes, avec choix sur DS1 uniquement."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from src.data_loader import DS1, DS2, DS2_STRICT, patient_id

ENSEMBLES = ["vote", "stacking"]


def load_split(split, peaks="annotated", data_dir="data/mitdb", cache_dir="outputs/cache",
               n_jobs=-1, lead="MLII", preprocessing=None, segmentation=None,
               with_literature=False, use_cache=True):
    """Cache isolé par sources et configuration, pas de réutilisation des caches historiques."""
    from joblib import Parallel, delayed
    from src.pipeline import full_options, build_dataset
    from src.feature_sets import _annotated_record
    from src.unsupervised import build_detected_dataset
    records = {"DS1": DS1, "DS2": DS2}[split]
    prep, seg = full_options(preprocessing, segmentation)
    root = Path(data_dir).resolve()
    signature = []
    for rec in records:
        for ext in (".hea", ".dat", ".atr"):
            f = root / (rec + ext)
            st = f.stat()
            signature.append((f.name, st.st_size, st.st_mtime_ns))
    opts = dict(schema=2, split=split, peaks=peaks, lead=lead, prep=prep, seg=seg,
                literature=with_literature, source=str(root), files=signature)
    key = hashlib.sha256(json.dumps(opts, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"unified_{split}_{key}.csv.gz"
    if use_cache and path.exists():
        return pd.read_csv(path, dtype={"record": str}, float_precision="round_trip")
    if peaks == "annotated":
        if with_literature:
            parts = Parallel(n_jobs=n_jobs)(delayed(_annotated_record)(r, root, lead, prep, seg) for r in records)
            df = pd.concat(parts, ignore_index=True)
        else:
            df = build_dataset(records, root, lead, prep, seg, n_jobs)
    else:
        df = build_detected_dataset(records, root, peaks, n_jobs=n_jobs, lead=lead,
                                    preprocessing=prep, segmentation=seg, with_literature=with_literature)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def training_labels(ds1, X1, labels="expert", k=None, seed=42, dominant_share=.15):
    """Apprend le clustering uniquement sur les patients d'entraînement du pli."""
    if labels == "expert":
        return ds1["label"].to_numpy(), None
    from src.unsupervised import ClusterModel, pseudo_labels_from_clusters
    cm = ClusterModel(labels, k or 2, seed=seed).fit(X1)
    return pseudo_labels_from_clusters(ds1["record"].to_numpy(), cm.labels_, dominant_share), cm


def fit_model(name, X, y, groups, reducer=None, balance="weights", seed=42):
    from sklearn.base import clone
    from src.ensemble import build_ensemble
    from src.models import build_pipeline, subsample_stratified
    if len(np.unique(y)) != 2:
        raise ValueError(f"{name}: les labels d'entraînement ne contiennent pas les deux classes")
    if name in ENSEMBLES:
        return build_ensemble(name, y, groups, seed, balance, reducer).fit(X, y)
    if name == "svm":
        X, y = subsample_stratified(X, y, 20000, seed)
    return build_pipeline(name, balance, y, seed, clone(reducer) if reducer is not None else None).fit(X, y)


def predict_model(model, X, threshold=None):
    from src.models import model_scores
    s = model_scores(model, X)
    p = model.predict(X) if threshold is None else (s >= threshold).astype(int)
    return p, s


def feature_names(df, feature_set, families):
    from src.feature_sets import columns_for
    from src.pipeline import select_features
    cols = select_features(columns_for(df, feature_set), families)
    if not cols:
        raise ValueError("Aucune caractéristique sélectionnée.")
    return cols


def run(name, models, peaks="annotated", labels="expert", feature_set="all37", reducer=None,
        k_clusters=None, cv_folds=5, final_test=False, data_dir="data/mitdb", n_jobs=-1, verbose=True,
        *, lead="MLII", preprocessing=None, segmentation=None, families="all", balance="weights",
        use_cache=True, min_recall=None, dominant_share=.15, save_model=None):
    from sklearn.model_selection import GroupKFold
    from src.evaluate import compute_metrics, best_threshold
    from src.pipeline import full_options
    from src.event_metrics import event_counts, summarize
    from src.data_loader import load_annotations, load_header

    if save_model and len(models) != 1:
        raise ValueError("--save-model nécessite un seul modèle.")
    if not 0 < dominant_share < 1:
        raise ValueError("Le seuil de groupe doit être dans ]0,1[.")
    prep, seg = full_options(preprocessing, segmentation)
    kwargs = dict(peaks=peaks, data_dir=data_dir, n_jobs=n_jobs, lead=lead, preprocessing=prep,
                  segmentation=seg, with_literature=feature_set=="lit15", use_cache=use_cache)
    ds1 = load_split("DS1", **kwargs)
    cols = feature_names(ds1, feature_set, families)
    X1 = ds1[cols].to_numpy(float)
    y_expert = ds1.label.to_numpy()
    groups = ds1.record.astype(str).map(patient_id).to_numpy()
    aami1 = ds1.aami.to_numpy()
    ev1 = y_expert >= 0
    rows, thresholds = [], {}
    if verbose:
        print(f"[{name}] DS1={len(ds1)} battements, {len(cols)} variables", flush=True)
    if cv_folds > 1:
        folds = list(GroupKFold(cv_folds).split(X1, y_expert, groups))
        for model in models:
            pred, scores, f1s = np.full(len(ds1), -1), np.full(len(ds1), np.nan), []
            for tr, va in folds:
                assert not set(groups[tr]) & set(groups[va])
                ytr, _ = training_labels(ds1.iloc[tr], X1[tr], labels, k_clusters, dominant_share=dominant_share)
                keep = ytr >= 0
                clf = fit_model(model, X1[tr][keep], ytr[keep], groups[tr][keep], reducer, balance)
                p, s = predict_model(clf, X1[va])
                pred[va] = p
                if s is not None:
                    scores[va] = s
                ev = ev1[va]
                if ev.any():
                    f1s.append(compute_metrics(y_expert[va][ev], p[ev], None, aami1[va][ev])["f1"])
            oof = scores[ev1]
            valid_scores = np.isfinite(oof).all()
            m = compute_metrics(y_expert[ev1], pred[ev1], oof if valid_scores else None, aami1[ev1])
            rows.append(dict(m, model=model, protocole="CV DS1", f1_mean_folds=float(np.mean(f1s)),
                             f1_std_folds=float(np.std(f1s))))
            if min_recall is not None:
                if not valid_scores:
                    raise ValueError("Scores OOF incomplets pour l'ajustement du seuil.")
                t, _, achieved = best_threshold(y_expert[ev1], oof, min_recall)
                if achieved < min_recall:
                    raise ValueError("Rappel minimal non atteint sur DS1.")
                thresholds[model] = t
                rows.append(dict(compute_metrics(y_expert[ev1], (oof >= t).astype(int), oof, aami1[ev1]),
                                 model=model, protocole="CV DS1 seuil OOF (exploratoire)", threshold=t))
            if verbose:
                print(f"  {model}: F1 moyen DS1={np.mean(f1s):.3f}", flush=True)

    if final_test or save_model:
        ytr, _ = training_labels(ds1, X1, labels, k_clusters, dominant_share=dominant_share)
        keep = ytr >= 0
        ds2 = load_split("DS2", **kwargs) if final_test else None
        for model in models:
            clf = fit_model(model, X1[keep], ytr[keep], groups[keep], reducer, balance)
            threshold = thresholds.get(model)
            if save_model:
                from src.inference import save_artifact
                save_artifact(save_model, clf, cols, lead, prep, seg, feature_set, peaks,
                              threshold, dict(model=model, labels=labels, balance=balance,
                                              training="MIT-BIH DS1", dominant_share=dominant_share,
                                              reducer=repr(reducer), k_clusters=k_clusters))
            if ds2 is None:
                continue
            X2 = ds2[cols].to_numpy(float)
            p, s = predict_model(clf, X2, threshold)
            ev = ds2.label.to_numpy() >= 0
            strict = ds2.record.astype(str).isin(DS2_STRICT).to_numpy()
            for prot, mask in [("test DS2", ev), ("test DS2 strict (sans 202)", ev & strict)]:
                m = compute_metrics(ds2.label.to_numpy()[mask], p[mask],
                                    None if s is None else s[mask], ds2.aami.to_numpy()[mask])
                rows.append(dict(m, model=model, protocole=prot, threshold=threshold))
            if peaks != "annotated":
                counts, strict_counts = [], []
                for rec, idx in ds2.groupby("record").indices.items():
                    rs, sy = load_annotations(data_dir, str(rec))
                    fs = load_header(data_dir, str(rec))["fs"]
                    c = event_counts(ds2.iloc[idx]['sample'], p[idx], rs, sy, fs, seg["bbb_abnormal"])
                    counts.append(c)
                    if str(rec) in DS2_STRICT:
                        strict_counts.append(c)
                for prot, c in [("événements DS2", counts), ("événements DS2 strict", strict_counts)]:
                    rows.append(dict(summarize(c), model=model, protocole=prot, threshold=threshold))
    if not rows and not save_model:
        raise ValueError("Choisir --cv, --final-test ou --save-model.")
    res = pd.DataFrame(rows)
    if len(res):
        res.insert(0, "experience", name)
        res.insert(1, "n_features", len(cols))
    return res
