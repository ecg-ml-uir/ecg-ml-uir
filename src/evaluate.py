"""Étape 7 : métriques et figures d'évaluation, adaptées au déséquilibre des classes.

Classe positive = 1 = battement anormal (S, V ou F).
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.data_loader import DS2_STRICT, patient_id
from src.models import build_pipeline, model_scores, subsample_stratified

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_acc": "Balanced accuracy",
    "precision": "Précision",
    "recall": "Recall (sensibilité)",
    "specificity": "Spécificité",
    "f1": "F1 (anormal)",
    "macro_f1": "Macro-F1",
    "roc_auc": "ROC-AUC",
    "recall_S": "Recall S",
    "recall_V": "Recall V",
    "recall_F": "Recall F",
}


def compute_metrics(y_true, y_pred, scores=None, aami=None):
    """Toutes les métriques de la classe anormale + le recall de chaque type AAMI.

    recall      : part des battements anormaux détectés
    précision   : part des alertes « anormal » qui sont justes
    spécificité : part des battements normaux reconnus comme normaux
    recall_S/V/F: part de chaque type AAMI classée anormale
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if scores is not None and len(np.unique(y_true)) == 2 and np.isfinite(scores).all():
        m["roc_auc"] = roc_auc_score(y_true, scores)
    if aami is not None:
        aami = np.asarray(aami)
        for c in ["S", "V", "F"]:
            mask = aami == c
            m[f"recall_{c}"] = float((y_pred[mask] == 1).mean()) if mask.any() else np.nan
    return m


def fit_predict(name, X_train, y_train, X_test, balance="weights", svm_max_train=20000, seed=42, reducer=None):
    """Entraîne un modèle et renvoie (prédictions, scores, temps d'entraînement, pipeline)."""
    Xtr, ytr = np.asarray(X_train), np.asarray(y_train)
    if name == "svm":
        Xtr, ytr = subsample_stratified(Xtr, ytr, svm_max_train, seed)
    # une copie neuve du réducteur à chaque entraînement : il n'apprend que sur ces données-là
    pipe = build_pipeline(name, balance, ytr, seed, None if reducer is None else clone(reducer))
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    t = time.time() - t0
    X_test = np.asarray(X_test)
    return pipe.predict(X_test), model_scores(pipe, X_test), t, pipe


def cross_validate_ds1(df, features, models, balance="weights", n_splits=5, seed=42, verbose=True, reducer=None, *, splitter="group", return_details=False, fold_assignment=None):
    """Validation croisée par patient sur DS1 (GroupKFold : un patient n'est jamais
    à la fois dans l'apprentissage et la validation). DS2 n'est pas utilisé.

    Renvoie le tableau des métriques par modèle et les scores « hors pli » (out-of-fold).
    """
    X, y = df[features].to_numpy(float), df["label"].to_numpy(int)
    groups = df["record"].astype(str).map(patient_id).to_numpy()   # regroupement par PATIENT
    aami = df["aami"].to_numpy()
    if splitter == "group":
        cv = GroupKFold(n_splits=n_splits)
    elif splitter == "stratified":
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        raise ValueError("splitter doit être group ou stratified")
    if fold_assignment is None:
        folds = list(cv.split(X, y, groups))
    else:
        assignment = np.array([fold_assignment[g] for g in groups])
        folds = [(np.flatnonzero(assignment != i), np.flatnonzero(assignment == i))
                 for i in sorted(set(assignment))]
        if len(folds) != n_splits:
            raise ValueError("Affectation fixe incomplète.")
    rows, oof, detail, patients, selected = [], {}, [], [], []
    from src.reduction import selected_features
    for name in models:
        pred = np.zeros(len(y), dtype=int)
        score = np.full(len(y), np.nan)
        t_total = 0.0
        fold_f1 = []
        for fold, (tr, va) in enumerate(folds, 1):
            assert not set(groups[tr]) & set(groups[va])
            p, s, t, pipe = fit_predict(name, X[tr], y[tr], X[va], balance, seed=seed, reducer=reducer)
            pred[va] = p
            if s is not None:
                score[va] = s
            t_total += t
            metrics = compute_metrics(y[va], p, s, aami[va])
            fold_f1.append(metrics["f1"])
            metrics.update(model=name, fold=fold, n_patients=len(set(groups[va])),
                           patients=" ".join(sorted(set(groups[va]))), n_train=len(tr), n_validation=len(va),
                           train_time_s=t, **{f"n_{c}": int((aami[va] == c).sum()) for c in "NSVF"})
            detail.append(metrics)
            chosen = selected_features(pipe, features)
            if chosen is not None:
                selected.extend(dict(model=name, fold=fold, feature=f, selected=f in chosen) for f in features)
            for patient in sorted(set(groups[va])):
                mask = groups[va] == patient
                pm = compute_metrics(y[va][mask], p[mask], None if s is None else s[mask], aami[va][mask])
                pm.update(model=name, fold=fold, patient=patient, n_beats=int(mask.sum()),
                          **{f"n_{c}": int((aami[va][mask] == c).sum()) for c in "NSVF"})
                patients.append(pm)
        m = compute_metrics(y, pred, score if np.isfinite(score).all() else None, aami)
        # F1 global sur les prédictions hors pli + dispersion entre plis (5 groupes de patients)
        m.update(model=name, train_time_s=round(t_total, 1), f1_std_folds=float(np.std(fold_f1)), f1_mean_folds=float(np.mean(fold_f1)),
                 f1_min_folds=float(np.min(fold_f1)), f1_max_folds=float(np.max(fold_f1)))
        rows.append(m)
        oof[name] = score
        if verbose:
            print(f"[CV DS1] {name:7s} F1={m['f1']:.3f}  recall={m['recall']:.3f}  précision={m['precision']:.3f}  "
                  f"recall S={m['recall_S']:.2f}  V={m['recall_V']:.2f}  ({t_total:.0f} s)", flush=True)
    result = (results_table(rows), oof)
    return (*result, pd.DataFrame(detail), pd.DataFrame(patients), pd.DataFrame(selected)) if return_details else result


def evaluate_on_ds2(ds1, ds2, features, models, balance="weights", seed=42, verbose=True, reducer=None):
    """Entraînement sur tout DS1, évaluation UNE fois sur DS2 (patients jamais vus)."""
    Xtr, ytr = ds1[features].to_numpy(float), ds1["label"].to_numpy(int)
    Xte, yte = ds2[features].to_numpy(float), ds2["label"].to_numpy(int)
    rows, preds, scores, pipes = [], {}, {}, {}
    for name in models:
        p, s, t, pipe = fit_predict(name, Xtr, ytr, Xte, balance, seed=seed, reducer=reducer)
        m = compute_metrics(yte, p, s, ds2["aami"].to_numpy())
        m.update(model=name, train_time_s=round(t, 1))
        rows.append(m)
        preds[name], scores[name], pipes[name] = p, s, pipe
        if verbose:
            print(f"[DS2] {name:7s} F1={m['f1']:.3f}  recall={m['recall']:.3f}  précision={m['precision']:.3f}  "
                  f"spécificité={m['specificity']:.3f}  recall S={m['recall_S']:.2f}  V={m['recall_V']:.2f}  "
                  f"F={m['recall_F']:.2f}  ({t:.0f} s)", flush=True)
    return results_table(rows), preds, scores, pipes


def strict_mask(df):
    """Battements de DS2 venant de patients absents de DS1 (tout DS2 sauf l'enregistrement 202)."""
    return df["record"].astype(str).isin(DS2_STRICT).to_numpy()


def evaluate_subset(ds2, preds, scores, mask, models):
    """Métriques sur une partie de DS2 (ex. test strict), à partir des prédictions déjà faites."""
    y, aami = ds2["label"].to_numpy()[mask], ds2["aami"].to_numpy()[mask]
    rows = []
    for name in models:
        s = scores.get(name)
        m = compute_metrics(y, preds[name][mask], None if s is None else s[mask], aami)
        m.update(model=name)
        rows.append(m)
    return results_table(rows)


def results_table(rows):
    cols = ["model", "accuracy", "balanced_acc", "precision", "recall", "specificity", "f1", "macro_f1",
            "roc_auc", "recall_S", "recall_V", "recall_F", "f1_std_folds", "f1_mean_folds", "f1_min_folds", "f1_max_folds", "tn", "fp", "fn", "tp", "train_time_s"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df.columns]]


def best_threshold(y_true, scores, min_recall=None):
    """Seuil de décision choisi sur DS1 (jamais sur DS2).

    min_recall=None : seuil qui maximise le F1.
    min_recall=0.8  : seuil qui maximise le F1 PARMI ceux qui gardent un recall >= 0.8
                      (en médical, rater une anomalie coûte plus cher qu'une fausse alerte).
    Renvoie (seuil, F1, recall) obtenus sur DS1.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    thresholds = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    best = None
    for t in thresholds:
        pred = (scores >= t).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        if min_recall is not None and rec < min_recall:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if best is None or f1 > best[1]:
            best = (float(t), float(f1), float(rec))
    if best is None:  # aucun seuil n'atteint le recall demandé : on prend le plus bas
        t = float(thresholds[0])
        pred = (scores >= t).astype(int)
        best = (t, float(f1_score(y_true, pred, zero_division=0)), float(recall_score(y_true, pred, zero_division=0)))
    return best


# ------------------------------------------------------------------ figures
COLORS = ["#c0392b", "#e67e22", "#2471a3", "#5b7083", "#27ae60", "#8e44ad"]


def plot_metric_bars(res, metrics, title, ax=None, labels=None):
    res = res.set_index("model")
    ax = ax or plt.subplots(figsize=(11, 4))[1]
    w = 0.8 / len(metrics)
    x = np.arange(len(res))
    for k, m in enumerate(metrics):
        ax.bar(x + k * w - 0.4 + w / 2, res[m].to_numpy(dtype=float), w,
               label=METRIC_LABELS.get(m, m), color=COLORS[k % len(COLORS)])
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(i, i) if labels else i for i in res.index], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=len(metrics), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.set_title(title, pad=30)
    return ax


def plot_confusions(preds, y_true, names, labels=None):
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        cm = confusion_matrix(y_true, preds[name], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["normal", "anormal"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["normal", "anormal"])
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        ax.set_title(labels.get(name, name) if labels else name, fontsize=10)
    plt.tight_layout()
    return fig


def plot_roc(scores, y_true, names, labels=None):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, name in enumerate(names):
        s = scores.get(name)
        if s is None:
            continue
        fpr, tpr, _ = roc_curve(y_true, s)
        auc = roc_auc_score(y_true, s)
        ax.plot(fpr, tpr, color=COLORS[k % len(COLORS)], label=f"{labels.get(name, name) if labels else name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="hasard")
    ax.set_xlabel("Taux de faux positifs (1 - spécificité)")
    ax.set_ylabel("Taux de vrais positifs (recall)")
    ax.set_title("Courbes ROC sur DS2")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig
