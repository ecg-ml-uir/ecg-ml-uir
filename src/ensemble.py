"""Ensembling (point 5 de l'énoncé) : vote souple et stacking des modèles du projet.

vote     : moyenne des probabilités de la régression logistique, du Random Forest et de XGBoost
           (le SVM est exclu : sans calibration, il ne donne pas de probabilité).
stacking : les mêmes modèles de base ; leurs scores hors pli, obtenus par validation croisée
           PAR PATIENT à l'intérieur des données d'apprentissage, alimentent une régression
           logistique finale. Aucun patient de validation n'est vu pendant l'apprentissage.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.models import build_pipeline

BASE_MODELS = ["logreg", "rf", "xgb"]


class SoftVote(BaseEstimator, ClassifierMixin):
    def __init__(self, models=tuple(BASE_MODELS), seed=42, balance="weights", reducer=None):
        self.models, self.seed = models, seed
        self.balance, self.reducer = balance, reducer

    def fit(self, X, y):
        self.pipes_ = [build_pipeline(m, self.balance, y, self.seed, clone(self.reducer) if self.reducer is not None else None).fit(X, y) for m in self.models]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.mean([pipe.predict_proba(X)[:, 1] for pipe in self.pipes_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class GroupStacking(BaseEstimator, ClassifierMixin):
    def __init__(self, groups=None, models=tuple(BASE_MODELS), n_splits=4, seed=42, balance="weights", reducer=None):
        self.groups, self.models, self.n_splits, self.seed = groups, models, n_splits, seed
        self.balance, self.reducer = balance, reducer

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if self.groups is None:
            raise ValueError("Le stacking nécessite les identifiants patients.")
        groups = np.asarray(self.groups)
        n_splits = min(self.n_splits, len(np.unique(groups)))
        if n_splits < 2:
            raise ValueError("Au moins deux patients requis pour le stacking.")
        meta = np.zeros((len(y), len(self.models)))
        for tr, va in GroupKFold(n_splits).split(X, y, groups):
            for j, m in enumerate(self.models):
                meta[va, j] = build_pipeline(m, self.balance, y[tr], self.seed, clone(self.reducer) if self.reducer is not None else None).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        self.final_ = LogisticRegression(class_weight="balanced", max_iter=2000).fit(meta, y)
        self.pipes_ = [build_pipeline(m, self.balance, y, self.seed, clone(self.reducer) if self.reducer is not None else None).fit(X, y) for m in self.models]
        self.classes_ = np.array([0, 1])
        return self

    def _meta(self, X):
        return np.column_stack([p.predict_proba(X)[:, 1] for p in self.pipes_])

    def predict_proba(self, X):
        return self.final_.predict_proba(self._meta(X))

    def predict(self, X):
        return self.final_.predict(self._meta(X))


def build_ensemble(kind, y_train=None, groups=None, seed=42, balance="weights", reducer=None):
    if kind == "vote":
        return SoftVote(seed=seed, balance=balance, reducer=reducer)
    if kind == "stacking":
        return GroupStacking(groups=groups, seed=seed, balance=balance, reducer=reducer)
    raise ValueError(f"Ensemble inconnu : {kind}")


def clone_ensemble(model):
    return clone(model)
