"""Prototype 3 - étapes 12 et 13 : battements sans annotations, clustering, pseudo-labels.

Principe : le signal est traité comme s'il n'avait AUCUNE annotation.
1. Les pics R sont détectés automatiquement (src/rpeak.py).
2. Chaque pic détecté donne une fenêtre et les mêmes features qu'au prototype 1
   (mêmes fonctions src/features.py : le prototype 3 réutilise le prototype 1).
3. Les annotations des experts ne servent qu'à ÉVALUER : chaque pic détecté est apparié
   (±150 ms) à une annotation pour connaître son type réel ; un pic non apparié est une
   fausse détection (aami = "X").
4. Clustering (K-means, CAH, DBSCAN) ajusté sur DS1 sans labels, puis règle explicite qui
   transforme un groupe en pseudo-label normal (0) / anormal (1).
"""
import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.segmentation import SegmentedBeats, compute_rr_intervals, extract_windows

UNMATCHED = "X"          # pic détecté sans annotation correspondante (fausse détection)


# --------------------------------------------------------------------------------------
# Dataset à partir des pics détectés
# --------------------------------------------------------------------------------------
def build_detected_record(record, data_dir="data/mitdb", detector="pan_tompkins", lead="MLII",
                          preprocessing=None, segmentation=None, with_literature=False):
    """Dataset d'un enregistrement à partir des pics DÉTECTÉS (aucune annotation en entrée).

    Colonnes : record, sample (pic détecté), ann_sample (annotation appariée ou -1),
    symbol, aami (N/S/V/F/Q, ou X si fausse détection), label (0/1 expert, -1 si inconnu),
    puis les 37 features du prototype 1 (et celles de la littérature si demandé).
    """
    from src.data_loader import load_record, lead_indices
    from src.signal_features import detected_features, annotate_detected
    rec = load_record(data_dir, str(record))
    idx = lead_indices(rec["sig_names"], lead)
    if idx is None:
        raise ValueError(f"{record}: MLII absente")
    signal = rec["signals"][:, idx]
    if len(idx) == 1:
        signal = signal[:, 0]
    df, _ = detected_features(signal, rec["fs"], detector, preprocessing, segmentation, with_literature)
    if df.empty:
        raise ValueError(f"{record}: aucun battement exploitable")
    df = annotate_detected(df, rec["ann_samples"], rec["ann_symbols"], rec["fs"],
                           (segmentation or {}).get("bbb_abnormal", False))
    df.insert(0, "record", str(record))
    return df


def build_detected_dataset(records, data_dir="data/mitdb", detector="pan_tompkins", n_jobs=-1, **kwargs):
    from joblib import Parallel, delayed
    parts = Parallel(n_jobs=n_jobs)(delayed(build_detected_record)(r, data_dir, detector, **kwargs)
                                    for r in records)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------------------
def make_scaler():
    """Imputation + standardisation, ajustées sur DS1 seulement."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def purity(true_labels, clusters):
    """Pureté : part des battements qui appartiennent à la classe majoritaire de leur groupe."""
    t = pd.Series(np.asarray(true_labels))
    c = pd.Series(np.asarray(clusters))
    return float(t.groupby(c).agg(lambda s: s.value_counts().iloc[0]).sum() / len(t))


def cluster_scores(aami, clusters):
    """ARI, NMI et pureté par rapport aux classes AAMI des experts (évaluation seulement)."""
    a = np.asarray(aami)
    mask = np.isin(a, ["N", "S", "V", "F"])
    return dict(ari=adjusted_rand_score(a[mask], clusters[mask]),
                nmi=normalized_mutual_info_score(a[mask], clusters[mask]),
                purity=purity(a[mask], clusters[mask]),
                n_clusters=int(len(set(clusters[mask]) - {-1})))


class ClusterModel:
    """Groupe de battements ajusté sur DS1, applicable ensuite à de nouveaux patients.

    kmeans : KMeans sur toutes les données standardisées.
    cah    : classification ascendante hiérarchique (Ward) sur un sous-échantillon,
             les autres battements sont rattachés au centre de groupe le plus proche.
    dbscan : DBSCAN dans l'espace PCA (10 composantes) d'un sous-échantillon ;
             rattachement d'un nouveau battement au point central le plus proche s'il est
             à moins de eps, sinon « bruit » (-1 = battement atypique).
    """

    def __init__(self, method="kmeans", k=4, seed=42, sample_size=8000, eps=None, min_samples=20):
        self.method, self.k, self.seed = method, k, seed
        self.sample_size, self.eps, self.min_samples = sample_size, eps, min_samples

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.scaler_ = make_scaler().fit(X)
        Z = self.scaler_.transform(X)
        if self.method == "kmeans":
            self.model_ = KMeans(self.k, n_init=10, random_state=self.seed).fit(Z)
            self.labels_ = self.model_.labels_
            return self
        idx = rng.choice(len(Z), size=min(self.sample_size, len(Z)), replace=False)
        if self.method == "cah":
            sub = AgglomerativeClustering(n_clusters=self.k, linkage="ward").fit_predict(Z[idx])
            self.centers_ = np.vstack([Z[idx][sub == c].mean(axis=0) for c in range(self.k)])
            self.labels_ = self._nearest_center(Z)
            return self
        if self.method == "dbscan":
            self.pca_ = PCA(n_components=min(10, Z.shape[1], len(idx)), random_state=self.seed).fit(Z[idx])
            P = self.pca_.transform(Z[idx])
            if self.eps is None:
                # rayon : 90e centile de la distance au min_samples-ième voisin (règle fixée d'avance)
                d, _ = NearestNeighbors(n_neighbors=min(self.min_samples, len(P))).fit(P).kneighbors(P)
                self.eps = float(np.percentile(d[:, -1], 90))
            db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(P)
            core = db.core_sample_indices_
            self.core_points_, self.core_labels_ = P[core], db.labels_[core]
            self.nn_ = (NearestNeighbors(n_neighbors=1).fit(self.core_points_) if len(core) else None)
            self.labels_ = self.predict(X)
            return self
        raise ValueError(f"Méthode de clustering inconnue : {self.method}")

    def _nearest_center(self, Z):
        d = ((Z[:, None, :] - self.centers_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def predict(self, X):
        Z = self.scaler_.transform(X)
        if self.method == "kmeans":
            return self.model_.predict(Z)
        if self.method == "cah":
            out = np.empty(len(Z), dtype=int)
            for s in range(0, len(Z), 20000):
                out[s:s + 20000] = self._nearest_center(Z[s:s + 20000])
            return out
        P = self.pca_.transform(Z)
        if self.nn_ is None:
            return np.full(len(P), -1, dtype=int)
        d, j = self.nn_.kneighbors(P)
        lab = self.core_labels_[j[:, 0]]
        lab[d[:, 0] > self.eps] = -1
        return lab


def silhouette(X_scaled, labels, seed=42, n=8000):
    """Silhouette sur un sous-échantillon (critère non supervisé, ne regarde pas les labels)."""
    rng = np.random.default_rng(seed)
    mask = labels != -1
    idx = np.flatnonzero(mask)
    if len(set(labels[idx])) < 2:
        return np.nan
    idx = rng.choice(idx, size=min(n, len(idx)), replace=False)
    return float(silhouette_score(X_scaled[idx], labels[idx]))


# --------------------------------------------------------------------------------------
# Pseudo-labels
# --------------------------------------------------------------------------------------
DOMINANT_SHARE = 0.15   # fixé AVANT les résultats


def pseudo_labels_from_clusters(records, clusters, dominant_share=DOMINANT_SHARE):
    """Règle « rythme dominant » : dans chaque enregistrement, un battement est NORMAL (0)
    si son groupe représente au moins 15 % des battements de cet enregistrement,
    sinon ANORMAL (1). Le bruit de DBSCAN (-1) est toujours anormal.

    Hypothèse clinique : chez un patient, la morphologie et le rythme dominants sont ceux
    du rythme de base ; les groupes minoritaires sont des battements atypiques.
    Limite connue : un patient avec beaucoup d'extrasystoles (ex. 208) peut avoir un groupe
    anormal majoritaire.
    """
    df = pd.DataFrame({"record": np.asarray(records), "cluster": np.asarray(clusters)})
    share = df.groupby(["record", "cluster"])["cluster"].transform("size") / \
        df.groupby("record")["cluster"].transform("size")
    pseudo = np.array((share < dominant_share).astype(int).to_numpy(), copy=True)
    pseudo[df["cluster"].to_numpy() == -1] = 1
    return pseudo
