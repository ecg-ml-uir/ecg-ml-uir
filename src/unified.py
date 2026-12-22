"""Pipeline unique : prototypes 1, 2 et 3 réunis dans une seule chaîne réglable.

    signal -> prétraitement -> pics R (annotés OU détectés) -> fenêtres + features
           -> [réduction de dimension] -> labels (experts OU issus du clustering)
           -> classifieur (5 modèles ou ensemble) -> évaluation

Ce module est appelé par main.py dès qu'une option du prototype 3 est utilisée
(--peaks, --labels, --feature-set lit15, ou un ensemble --model vote/stacking).
Les choix restent faits sur DS1 (validation croisée par patient) ; DS2 seulement avec --final-test.
L'évaluation se fait toujours contre les annotations des experts : avec des pics détectés,
seuls les battements appariés à une annotation N/S/V/F (±150 ms) sont notés.
"""
import numpy as np
import pandas as pd

from src.data_loader import DS1, DS2, DS2_STRICT, patient_id

ENSEMBLES = ["vote", "stacking"]


def load_split(split, peaks="annotated", data_dir="data/mitdb", cache_dir="outputs/cache", n_jobs=-1):
    """Dataset d'un split : pics annotés (prototype 1) ou pics détectés (prototype 3)."""
    from pathlib import Path

    from src.feature_sets import load_annotated
    if peaks == "annotated":
        return load_annotated(split, data_dir, cache_dir, n_jobs)
    from src.unsupervised import build_detected_dataset
    path = Path(cache_dir) / f"detected_lit_{peaks}_{split}.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"record": str})
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_detected_dataset({"DS1": DS1, "DS2": DS2}[split], data_dir, peaks, n_jobs=n_jobs,
                                with_literature=True)
    df.to_csv(path, index=False)
    return df


def training_labels(ds1, X1, labels="expert", k=None, seed=42):
    """Labels d'apprentissage : experts, ou pseudo-labels issus d'un clustering ajusté sans labels."""
    if labels == "expert":
        return ds1["label"].to_numpy(), None
    from src.unsupervised import ClusterModel, pseudo_labels_from_clusters
    cm = ClusterModel(labels, k or 2, seed=seed).fit(X1)
    return pseudo_labels_from_clusters(ds1["record"].to_numpy(), cm.labels_), cm


def _fit_predict(name, Xtr, ytr, Xte, groups_tr, reducer, seed=42):
    from src.ensemble import build_ensemble
    from src.evaluate import fit_predict
    from src.models import model_scores
    if name in ENSEMBLES:
        if reducer is not None:
            raise SystemExit("Les ensembles s'utilisent sans --dim-red.")
        m = build_ensemble(name, ytr, groups_tr, seed).fit(Xtr, ytr)
        return m.predict(Xte), model_scores(m, Xte)
    p, s, _, _ = fit_predict(name, Xtr, ytr, Xte, reducer=reducer, seed=seed)
    return p, s


def run(name, models, peaks="annotated", labels="expert", feature_set="all37", reducer=None, k_clusters=None,
        cv_folds=5, final_test=False, data_dir="data/mitdb", n_jobs=-1, verbose=True):
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    from src.evaluate import compute_metrics, results_table
    from src.feature_sets import columns_for

    ds1 = load_split("DS1", peaks, data_dir, n_jobs=n_jobs)
    cols = columns_for(ds1, feature_set)
    X1 = ds1[cols].to_numpy(float)
    y_expert = ds1["label"].to_numpy()
    groups = ds1["record"].astype(str).map(patient_id).to_numpy()
    if verbose:
        print(f"[{name}] pics={peaks} labels={labels} variables={feature_set} ({len(cols)}) "
              f"battements DS1={len(ds1)}", flush=True)
    rows = []
    if cv_folds and cv_folds > 1:
        for model in models:
            pred = np.full(len(ds1), -1)
            f1s = []
            for tr, va in GroupKFold(cv_folds).split(X1, y_expert, groups):
                # les pseudo-labels sont recalculés dans chaque pli, sur les seuls patients d'apprentissage
                ytr, _ = training_labels(ds1.iloc[tr], X1[tr], labels, k_clusters)
                keep = ytr >= 0
                p, _ = _fit_predict(model, X1[tr][keep], ytr[keep], X1[va], groups[tr][keep],
                                    None if reducer is None else clone(reducer))
                pred[va] = p
                ev = y_expert[va] >= 0
                f1s.append(compute_metrics(y_expert[va][ev], p[ev], None, ds1["aami"].to_numpy()[va][ev])["f1"])
            ev = y_expert >= 0
            m = compute_metrics(y_expert[ev], pred[ev], None, ds1["aami"].to_numpy()[ev])
            m.update(model=model, protocole="CV DS1", f1_mean_folds=float(np.mean(f1s)),
                     f1_std_folds=float(np.std(f1s)))
            rows.append(m)
    if final_test:
        ds2 = load_split("DS2", peaks, data_dir, n_jobs=n_jobs)
        X2 = ds2[cols].to_numpy(float)
        ev = ds2["label"].to_numpy() >= 0
        y2, a2 = ds2["label"].to_numpy()[ev], ds2["aami"].to_numpy()[ev]
        strict = ds2["record"].astype(str).isin(DS2_STRICT).to_numpy()[ev]
        ytr, _ = training_labels(ds1, X1, labels, k_clusters)
        keep = ytr >= 0
        for model in models:
            p, s = _fit_predict(model, X1[keep], ytr[keep], X2[ev], groups[keep], reducer)
            for prot, mask in [("test DS2", np.ones(len(y2), bool)), ("test DS2 strict (sans 202)", strict)]:
                m = compute_metrics(y2[mask], p[mask], None if s is None else s[mask], a2[mask])
                m.update(model=model, protocole=prot)
                rows.append(m)
    if not rows:
        raise SystemExit("Choisir une validation croisée (--cv 5) ou --final-test.")
    res = results_table(rows)
    res.insert(0, "protocole", [r["protocole"] for r in rows])
    res.insert(0, "experience", name)
    res.insert(1, "n_features", len(cols))
    for c in ["f1_mean_folds", "f1_std_folds"]:
        if c not in res:
            res[c] = np.nan
    return res
