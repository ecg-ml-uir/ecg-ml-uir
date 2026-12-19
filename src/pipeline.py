"""Étape 8 : assemblage du pipeline complet (prétraitement -> segmentation -> features -> modèle).

Une « configuration » = dérivation + options de prétraitement + options de segmentation.
Chaque configuration produit un dataset DS1 et un dataset DS2, mis en cache sur disque
(outputs/cache/) pour ne pas tout recalculer à chaque expérience.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import DS1, DS2
from src.models import feature_columns

DEFAULT_PREPROCESSING = {"baseline": "median", "filter_method": "bandpass", "norm": "zscore",
                         "low": 0.5, "high": 40.0, "order": 4}
DEFAULT_SEGMENTATION = {"pre": 0.25, "post": 0.45, "search_seconds": 0.05, "local_window": 10,
                        "align": True, "bbb_abnormal": False}

# Familles de features : nom de la famille -> test sur le nom de colonne
FAMILIES = {
    "rr": "Rythme (intervalles RR)",
    "stats": "Statistiques (moyenne, écart-type, énergie, skewness, kurtosis, entropie)",
    "morpho": "Morphologie du QRS (amplitude, largeur, aire, pentes)",
    "welch": "Spectre de Welch",
    "dwt": "Ondelettes discrètes (DWT db4)",
    "stft": "STFT (temps-fréquence)",
    "cwt": "Ondelettes continues (CWT Morlet)",
}


def family_of(column):
    """Famille d'une colonne de feature (voir FAMILIES)."""
    if column.startswith("rr_"):
        return "rr"
    name = column.split("_", 1)[1] if column.startswith("lead") else column
    if name.startswith("qrs_"):
        return "morpho"
    if name.startswith(("psd_", "spectral_")):
        return "welch"
    for fam in ("dwt", "stft", "cwt"):
        if name.startswith(fam + "_"):
            return fam
    return "stats"


def select_features(columns, families="all"):
    """Colonnes appartenant aux familles demandées ('all' = toutes)."""
    if families in ("all", None) or families == ["all"]:
        return list(columns)
    families = [families] if isinstance(families, str) else list(families)
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"Familles inconnues : {sorted(unknown)} ; choix : {list(FAMILIES)}")
    return [c for c in columns if family_of(c) in families]


def full_options(preprocessing=None, segmentation=None):
    prep = {**DEFAULT_PREPROCESSING, **(preprocessing or {})}
    seg = {**DEFAULT_SEGMENTATION, **(segmentation or {})}
    return prep, seg


def config_key(lead="MLII", preprocessing=None, segmentation=None):
    """Identifiant court et stable d'une configuration (sert de nom de fichier de cache)."""
    prep, seg = full_options(preprocessing, segmentation)
    text = json.dumps({"lead": lead, "prep": prep, "seg": seg}, sort_keys=True)
    return hashlib.md5(text.encode()).hexdigest()[:10]


def _one_record(record, data_dir, lead, prep, seg):
    """Dataset d'un enregistrement (appelé en parallèle)."""
    from src.dataset import build_multi_record_dataset
    with contextlib.redirect_stdout(io.StringIO()):
        return build_multi_record_dataset([record], Path(data_dir), lead,
                                          preprocessing_kwargs=prep, segmentation_kwargs=seg)


def build_dataset(records, data_dir="data/mitdb", lead="MLII", preprocessing=None, segmentation=None, n_jobs=-1):
    """Construit le dataset de plusieurs enregistrements, en parallèle sur les cœurs du processeur."""
    from joblib import Parallel, delayed
    prep, seg = full_options(preprocessing, segmentation)
    parts = Parallel(n_jobs=n_jobs)(delayed(_one_record)(str(r), str(data_dir), lead, prep, seg) for r in records)
    return pd.concat(parts, ignore_index=True)


def load_or_build(split, data_dir="data/mitdb", lead="MLII", preprocessing=None, segmentation=None,
                  cache_dir="outputs/cache", use_cache=True, n_jobs=-1, verbose=True):
    """Dataset DS1 ou DS2 d'une configuration, relu depuis le cache s'il existe."""
    records = {"DS1": DS1, "DS2": DS2}[split]
    key = config_key(lead, preprocessing, segmentation)
    prep, seg = full_options(preprocessing, segmentation)
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{key}_{split}.csv.gz"
    is_default = lead == "MLII" and (prep, seg) == full_options()
    step6 = Path("outputs/datasets") / f"dataset_{split}.csv"
    if use_cache:
        if path.exists():
            if verbose:
                print(f"  {split} : cache {path.name}")
            return pd.read_csv(path, dtype={"record": str}, float_precision="round_trip")
        if is_default and step6.exists():
            df = pd.read_csv(step6, dtype={"record": str})
            if len(feature_columns(df)) == 37:
                if verbose:
                    print(f"  {split} : dataset de l'étape 6 ({step6})")
                return df
    if verbose:
        print(f"  {split} : construction ({len(records)} enregistrements)...", flush=True)
    df = build_dataset(records, data_dir, lead, prep, seg, n_jobs)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        (cache_dir / f"{key}.json").write_text(json.dumps({"lead": lead, "preprocessing": prep,
                                                           "segmentation": seg}, indent=2))
    return pd.read_csv(path, dtype={"record": str}, float_precision="round_trip") if use_cache else df


def run_configuration(name, models=("logreg",), lead="MLII", preprocessing=None, segmentation=None,
                      families="all", balance="weights", cv_folds=5, data_dir="data/mitdb",
                      cache_dir="outputs/cache", use_cache=True, n_jobs=-1, min_recall=None, verbose=True,
                      reducer=None, test_ds2=False):
    """Une expérience : validation croisée DS1, puis test DS2 uniquement sur autorisation explicite.

    reducer : réduction de dimension du prototype 2 (src/reduction.make_reducer), ou None.

    Renvoie un DataFrame avec une ligne par (modèle, protocole) :
    protocole 'CV DS1' (sert à DÉCIDER), 'test DS2' (découpage de référence de de Chazal) et
    'test DS2 strict (sans 202)' : seulement des patients absents de DS1 (202 = même patient que 201).
    """
    from src.evaluate import (best_threshold, compute_metrics, cross_validate_ds1, evaluate_on_ds2,
                              evaluate_subset, strict_mask)

    if verbose:
        print(f"[{name}]", flush=True)
    ds1 = load_or_build("DS1", data_dir, lead, preprocessing, segmentation, cache_dir, use_cache, n_jobs, verbose)
    features = select_features(feature_columns(ds1), families)
    rows = []
    oof = {}
    if cv_folds and cv_folds > 1:
        cv, oof = cross_validate_ds1(ds1, features, list(models), balance, cv_folds, verbose=False, reducer=reducer)
        cv.insert(0, "protocole", "CV DS1")
        rows.append(cv)
    if not test_ds2:
        if not rows:
            raise ValueError("Choisir une CV ou autoriser explicitement le test final.")
        if min_recall is not None and oof:
            extra=[]
            y=ds1["label"].to_numpy()
            for m in models:
                if not np.isfinite(oof[m]).all():continue
                thr, _, _=best_threshold(y,oof[m],min_recall=min_recall)
                met=compute_metrics(y,(oof[m]>=thr).astype(int),oof[m],ds1["aami"].to_numpy())
                met.update(model=m,protocole=f"CV DS1, seuil ajusté OOF (exploratoire, {thr:.3f})")
                extra.append(met)
            if extra:rows.append(pd.DataFrame(extra))
        res = pd.concat(rows, ignore_index=True)
        res.insert(0, "experience", name)
        res.insert(1, "n_features", len(features))
        return res
    ds2 = load_or_build("DS2", data_dir, lead, preprocessing, segmentation, cache_dir, use_cache, n_jobs, verbose)
    test, preds, scores, _ = evaluate_on_ds2(ds1, ds2, features, list(models), balance, verbose=False, reducer=reducer)
    test.insert(0, "protocole", "test DS2")
    rows.append(test)
    strict = evaluate_subset(ds2, preds, scores, strict_mask(ds2), list(models))
    strict.insert(0, "protocole", "test DS2 strict (sans 202)")
    rows.append(strict)
    if min_recall is not None and oof:
        y1, y2 = ds1["label"].to_numpy(), ds2["label"].to_numpy()
        extra = []
        for m in models:
            if scores.get(m) is None or not np.isfinite(oof[m]).all():
                continue
            thr, _, _ = best_threshold(y1, oof[m], min_recall=min_recall)
            met = compute_metrics(y2, (scores[m] >= thr).astype(int), scores[m], ds2["aami"].to_numpy())
            met.update(model=m, protocole=f"test DS2, seuil DS1 recall>={min_recall:.2f} ({thr:.3f})")
            extra.append(met)
        if extra:
            rows.append(pd.DataFrame(extra))
    res = pd.concat(rows, ignore_index=True)
    res.insert(0, "experience", name)
    res.insert(1, "n_features", len(features))
    res["n_train"], res["n_test"] = len(ds1), len(ds2)
    if verbose:
        for _, r in res.iterrows():
            print(f"   {r['protocole'][:15]:15s} {r['model']:6s} F1={r['f1']:.3f} recall={r['recall']:.3f} "
                  f"précision={r['precision']:.3f} S={r['recall_S']:.2f} V={r['recall_V']:.2f}", flush=True)
    return res
