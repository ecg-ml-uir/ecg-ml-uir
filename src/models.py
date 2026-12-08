"""Étape 7 : modèles de classification et gestion du déséquilibre des classes.

Chaque modèle est un pipeline scikit-learn :
    imputation (médiane) -> standardisation -> [SMOTE] -> classifieur
Toutes les étapes sont ajustées sur les données d'apprentissage uniquement,
puis appliquées telles quelles aux données de test : aucune fuite d'information.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ["dummy", "logreg", "svm", "rf", "knn", "xgb"]
MODEL_LABELS = {
    "dummy": "Dummy (toujours normal)",
    "logreg": "Régression logistique",
    "svm": "SVM (noyau RBF)",
    "rf": "Random Forest",
    "knn": "KNN",
    "xgb": "XGBoost",
}
META_COLUMNS = ["record", "sample", "r_peak", "symbol", "aami", "label"]


def feature_columns(df):
    """Colonnes de features : tout sauf les métadonnées."""
    return [c for c in df.columns if c not in META_COLUMNS]


def make_classifier(name, balance="weights", y_train=None, seed=42):
    """Crée le classifieur.

    balance = "weights" : les erreurs sur la classe rare (anormal) coûtent plus cher
              (class_weight='balanced', ou scale_pos_weight pour XGBoost).
    balance = "smote" ou "none" : pas de pondération dans le modèle.
    """
    weighted = balance == "weights"
    cw = "balanced" if weighted else None
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(max_iter=5000, C=1.0, class_weight=cw)
    if name == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw, cache_size=1000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed,
                                      class_weight="balanced_subsample" if weighted else None)
    if name == "knn":
        # Le KNN n'accepte pas de poids de classe : seul SMOTE peut l'aider face au déséquilibre
        return KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    if name == "xgb":
        from xgboost import XGBClassifier
        spw = 1.0
        if weighted and y_train is not None:
            spw = float((np.asarray(y_train) == 0).sum() / max(1, (np.asarray(y_train) == 1).sum()))
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                             n_jobs=-1, random_state=seed)
    raise ValueError(f"Modèle inconnu : {name}")


def build_pipeline(name, balance="weights", y_train=None, seed=42, reducer=None):
    """Pipeline complet. `reducer` est réservé au prototype 2 (PCA, sélection de features)."""
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if reducer is not None:
        steps.append(("reduce", reducer))
    clf = make_classifier(name, balance, y_train, seed)
    if balance == "smote" and name != "dummy":
        steps += [("smote", SMOTE(random_state=seed)), ("clf", clf)]
        return ImbPipeline(steps)
    steps.append(("clf", clf))
    return Pipeline(steps)


def subsample_stratified(X, y, max_n, seed=42):
    """Sous-échantillon stratifié (pour le SVM, dont le temps de calcul croît vite avec n)."""
    X, y = np.asarray(X), np.asarray(y)
    if max_n is None or len(y) <= max_n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        k = max(1, int(round(max_n * len(ic) / len(y))))
        idx.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
    idx = np.sort(np.concatenate(idx))
    return X[idx], y[idx]


def model_scores(pipe, X):
    """Score continu (probabilité d'être anormal, ou distance à la frontière pour le SVM)."""
    clf = pipe.steps[-1][1] if hasattr(pipe, "steps") else pipe
    if hasattr(clf, "predict_proba") and not isinstance(clf, SVC):
        proba = pipe.predict_proba(X)
        return proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X))
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(X)
    return None
