"""Prototype 2 : réduction de dimension (PCA et sélection de features).

Chaque méthode renvoie un transformateur scikit-learn qui se place dans le pipeline
après la standardisation et avant le classifieur :

    imputation -> standardisation -> RÉDUCTION -> [SMOTE] -> classifieur

Il est donc ajusté sur les données d'apprentissage seulement, à chaque pli de la
validation croisée : aucune fuite d'information vers la validation ou le test.

Deux familles de méthodes :
- extraction (PCA) : fabrique k nouvelles variables, combinaisons des 37 features,
  sans regarder les labels ;
- sélection (ANOVA, information mutuelle, RFE, Random Forest) : garde k features
  d'origine, choisies en regardant les labels ; elles restent interprétables.
"""
from functools import partial

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

REDUCTION_METHODS = {
    "pca": "PCA (extraction, sans les labels)",
    "anova": "Sélection ANOVA F (filtre)",
    "mi": "Sélection par information mutuelle (filtre)",
    "rfe": "Élimination récursive avec régression logistique (wrapper)",
    "rf": "Importance du Random Forest (embarquée)",
}


def make_reducer(method, k, seed=42):
    """Transformateur de réduction.

    method : 'pca', 'anova', 'mi', 'rfe' ou 'rf' (voir REDUCTION_METHODS), ou 'none'.
    k      : nombre de composantes ou de features gardées. Pour la PCA, un nombre entre 0 et 1
             signifie « la part de variance à garder » (ex. 0.95).
    """
    if method in (None, "none"):
        return None
    if method == "pca":
        return PCA(n_components=k, random_state=seed)
    if method == "anova":
        return SelectKBest(f_classif, k=k)
    if method == "mi":
        return SelectKBest(partial(mutual_info_classif, random_state=seed), k=k)
    if method == "rfe":
        est = LogisticRegression(max_iter=2000, class_weight="balanced")
        return RFE(est, n_features_to_select=k, step=2)
    if method == "rf":
        est = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
        return SelectFromModel(est, max_features=k, threshold=-np.inf)
    raise ValueError(f"Méthode inconnue : {method} ; choix : {list(REDUCTION_METHODS)} ou 'none'")


def selected_features(pipe, feature_names):
    """Noms des features gardées par l'étape de sélection d'un pipeline entraîné (None pour la PCA)."""
    steps = dict(pipe.steps) if hasattr(pipe, "steps") else {}
    red = steps.get("reduce")
    if red is None or not hasattr(red, "get_support"):
        return None
    return [f for f, keep in zip(feature_names, red.get_support()) if keep]


def n_components_for_variance(pca, share):
    """Plus petit nombre de composantes d'une PCA ajustée qui explique au moins `share` de la variance."""
    cum = np.cumsum(pca.explained_variance_ratio_)
    return int(np.searchsorted(cum, share) + 1)
