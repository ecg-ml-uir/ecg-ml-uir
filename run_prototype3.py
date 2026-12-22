"""Prototype 3 : analyse sans annotations (point 4 de l'énoncé) et labels automatiques (points 5-6).

Étapes (chacune met ses résultats dans outputs/etapeXX/ et peut être relancée seule) :
  11  détection des pics R : Pan-Tompkins (groupe) et NeuroKit2, comparés aux annotations ;
  12  battements à partir des pics détectés, clustering K-means / CAH / DBSCAN sur DS1,
      comparaison des groupes avec les annotations (ARI, NMI, pureté) ;
  13  pseudo-labels issus des groupes, mêmes classifieurs entraînés sur labels experts et,
      séparément, sur pseudo-labels ; un seul test sur DS2 (et DS2 strict) ;
  14  classification finale avec labels experts : 5 modèles + vote + stacking (jeux 15 et 37).

Règles fixées avant les résultats :
  - détecteur retenu : meilleur F1 de détection sur DS1 ;
  - k de K-means et de la CAH : meilleure silhouette sur DS1 (critère sans labels), chaque
    groupe devant contenir au moins 1 % des battements ;
  - pseudo-labels : règle du rythme dominant (src/unsupervised.pseudo_labels_from_clusters) ;
  - DS2 n'est utilisé qu'une fois, pour le test final de l'étape 13.

Usage : python run_prototype3.py [--steps 11 12 13 14]
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import BEAT_SYMBOLS, DS1, DS2, DS2_STRICT, patient_id

warnings.filterwarnings("ignore")
DATA = "data/mitdb"
DETECTORS = ["pan_tompkins", "nk_neurokit", "nk_pantompkins1985", "nk_hamilton2002", "nk_elgendi2010"]
MODELS = ["logreg", "knn", "svm", "rf", "xgb"]
K_GRID = [2, 3, 4, 5, 6, 8, 10, 12]
MIN_CLUSTER_SHARE = 0.01
FEATURE_SET = "all37"          # jeu de variables du projet (option --features) : les 37 du prototype 1


def out(step):
    p = Path(f"outputs/etape{step}")
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------- 11
def _detect_one(record, detector):
    import contextlib
    import io

    from src.preprocessing import prepare_record
    from src.rpeak import detect_r_peaks, detection_metrics
    with contextlib.redirect_stdout(io.StringIO()):
        rec, processed = prepare_record(DATA, record, "MLII")
    ref = rec["ann_samples"][np.isin(rec["ann_symbols"], list(BEAT_SYMBOLS))]
    t = time.time()
    det = detect_r_peaks(processed.filtered, rec["fs"], detector)
    m = detection_metrics(det, ref, rec["fs"])
    m.update(record=record, split="DS1" if record in DS1 else "DS2", detector=detector,
             n_reference=len(ref), n_detected=len(det), time_s=time.time() - t)
    return m


def step11():
    from joblib import Parallel, delayed
    o = out(11)
    jobs = [(r, d) for d in DETECTORS for r in DS1 + DS2]
    rows = Parallel(n_jobs=-1)(delayed(_detect_one)(r, d) for r, d in jobs)
    per = pd.DataFrame(rows)
    per.to_csv(o / "detection_par_enregistrement.csv", index=False)
    agg = per.groupby(["split", "detector"])[["tp", "fn", "fp"]].sum().reset_index()
    agg["se"] = agg.tp / (agg.tp + agg.fn)
    agg["ppv"] = agg.tp / (agg.tp + agg.fp)
    agg["f1_detection"] = 2 * agg.se * agg.ppv / (agg.se + agg.ppv)
    err = per.groupby(["split", "detector"]).err_abs_median_ms.median().rename("err_abs_median_ms")
    agg = agg.merge(err, on=["split", "detector"])
    agg.to_csv(o / "detection_resume.csv", index=False)
    ds1 = agg[agg.split == "DS1"].sort_values("f1_detection", ascending=False)
    chosen = ds1.iloc[0].detector
    (o / "detecteur_retenu.json").write_text(json.dumps({"detector": chosen,
                                                         "rule": "meilleur F1 de détection sur DS1"}))
    print(agg.round(4).to_string(index=False))
    print("Détecteur retenu (DS1) :", chosen)
    _figure_detection(per, o)
    _figure_pan_tompkins(o)
    return chosen


def _figure_detection(per, o):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    d = per.groupby(["detector"]).apply(lambda g: pd.Series({
        "Se": g.tp.sum() / (g.tp.sum() + g.fn.sum()), "+P": g.tp.sum() / (g.tp.sum() + g.fp.sum())}))
    d.plot.bar(ax=ax, color=["#14213D", "#C8374B"], rot=15)
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("sur les 44 enregistrements")
    ax.set_title("Détection des pics R : sensibilité et valeur prédictive positive (tolérance 150 ms)")
    fig.tight_layout()
    fig.savefig(o / "detection_se_ppv.png", dpi=150)
    plt.close(fig)


def _figure_pan_tompkins(o, record="208"):
    import contextlib
    import io

    import matplotlib.pyplot as plt

    from src.preprocessing import prepare_record
    from src.rpeak import pan_tompkins, pan_tompkins_signals
    with contextlib.redirect_stdout(io.StringIO()):
        rec, p = prepare_record(DATA, record, "MLII")
    fs = rec["fs"]
    sl = slice(int(60 * fs), int(66 * fs))
    x = p.filtered
    f, d, s, integ = pan_tompkins_signals(x, fs)
    peaks = pan_tompkins(x, fs)
    t = np.arange(len(x))[sl] / fs
    ann = rec["ann_samples"][np.isin(rec["ann_symbols"], list(BEAT_SYMBOLS))]
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for ax, y, title in zip(axes, [x, f, d, s, integ],
                            ["ECG prétraité (0,5-40 Hz)", "Passe-bande 5-15 Hz", "Dérivée",
                             "Carré", "Intégration glissante 150 ms"]):
        ax.plot(t, y[sl], color="#14213D", lw=0.8)
        ax.set_title(title, fontsize=9, loc="left")
    pk = peaks[(peaks >= sl.start) & (peaks < sl.stop)]
    an = ann[(ann >= sl.start) & (ann < sl.stop)]
    axes[0].plot(pk / fs, x[pk], "o", color="#C8374B", ms=5, label="pics détectés")
    axes[0].plot(an / fs, x[an] - 0.3, "^", color="#3B8B5A", ms=5, label="annotations (évaluation)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("temps (s), enregistrement 208")
    fig.tight_layout()
    fig.savefig(o / "pan_tompkins_etapes_208.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------- 12
def detected_dataset(split, detector):
    from src.unsupervised import build_detected_dataset
    path = Path("outputs/cache") / f"detected_lit_{detector}_{split}.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"record": str})
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_detected_dataset({"DS1": DS1, "DS2": DS2}[split], DATA, detector, with_literature=True, segmentation={"align": False})
    df.to_csv(path, index=False)
    return df


def feature_cols(df):
    from src.feature_sets import columns_for
    return columns_for(df, FEATURE_SET)


def step12(detector):
    from src.unsupervised import ClusterModel, cluster_scores, silhouette
    o = out(12)
    ds1 = detected_dataset("DS1", detector)
    feats = feature_cols(ds1)
    X = ds1[feats].to_numpy(float)
    rows = []
    models = {}
    for method in ["kmeans", "cah"]:
        for k in K_GRID:
            t = time.time()
            cm = ClusterModel(method, k).fit(X)
            Z = cm.scaler_.transform(X)
            sil = silhouette(Z, cm.labels_)
            sc = cluster_scores(ds1.aami.to_numpy(), cm.labels_)
            share = np.bincount(cm.labels_, minlength=k) / len(cm.labels_)
            rows.append(dict(method=method, k=k, silhouette=sil, **sc, min_share=float(share.min()),
                             time_s=time.time() - t))
            models[(method, k)] = cm
            print(f"{method:6s} k={k:2d} silhouette={sil:.3f} ARI={sc['ari']:.3f} NMI={sc['nmi']:.3f} "
                  f"pureté={sc['purity']:.3f}", flush=True)
    cm = ClusterModel("dbscan").fit(X)
    Z = cm.scaler_.transform(X)
    sc = cluster_scores(ds1.aami.to_numpy(), cm.labels_)
    rows.append(dict(method="dbscan", k=sc["n_clusters"], silhouette=silhouette(Z, cm.labels_), **sc,
                     eps=cm.eps, noise_share=float((cm.labels_ == -1).mean())))
    models[("dbscan", None)] = cm
    print(f"dbscan eps={cm.eps:.2f} groupes={sc['n_clusters']} bruit={(cm.labels_ == -1).mean():.1%} "
          f"ARI={sc['ari']:.3f} NMI={sc['nmi']:.3f} pureté={sc['purity']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(o / "clustering_ds1.csv", index=False)
    chosen = {}
    for method in ["kmeans", "cah"]:
        # garde-fou non supervisé : un groupe de moins de 1 % des battements n'est pas une
        # structure mais un îlot de points extrêmes (la silhouette le favorise artificiellement)
        ok = res[(res.method == method) & (res.min_share >= MIN_CLUSTER_SHARE)]
        r = ok.sort_values("silhouette", ascending=False).iloc[0]
        chosen[method] = int(r.k)
    chosen["dbscan"] = None
    (o / "k_retenu.json").write_text(json.dumps({**chosen, "rule": "meilleure silhouette sur DS1, "
                                                 "chaque groupe >= 1 % des battements"}))
    # tableau croisé groupe x classe AAMI pour les configurations retenues
    tabs = []
    for method, k in chosen.items():
        lab = models[(method, k)].labels_
        tab = pd.crosstab(pd.Series(lab, name="groupe"), pd.Series(ds1.aami.to_numpy(), name="aami"))
        tab.insert(0, "methode", method)
        tabs.append(tab.reset_index())
    pd.concat(tabs).to_csv(o / "groupes_x_classes_ds1.csv", index=False)
    _figure_clustering(res, o)
    _figure_projection(ds1, feats, models[("kmeans", chosen["kmeans"])], o)
    print("k retenus :", chosen)
    return chosen


def _figure_clustering(res, o):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric in zip(axes, ["silhouette", "ari", "nmi"]):
        for method, color in [("kmeans", "#14213D"), ("cah", "#C8374B")]:
            d = res[res.method == method]
            ax.plot(d.k, d[metric], "o-", color=color, label=method.upper() if method == "cah" else "K-means")
        db = res[res.method == "dbscan"]
        ax.axhline(db[metric].iloc[0], ls="--", color="#3B8B5A", label="DBSCAN")
        ax.set_title(metric.upper() if metric != "silhouette" else "Silhouette (sans labels)")
        ax.set_xlabel("nombre de groupes k")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(o / "clustering_selon_k.png", dpi=150)
    plt.close(fig)


def _figure_projection(ds1, feats, cm, o):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    Z = cm.scaler_.transform(ds1[feats].to_numpy(float))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(15000, len(Z)), replace=False)
    P = PCA(2, random_state=0).fit_transform(Z[idx])
    lo, hi = np.percentile(P, [1, 99], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"N": "#B8C0CC", "S": "#E08E2B", "V": "#C8374B", "F": "#6A4C93", "Q": "#555", "X": "#000"}
    a = ds1.aami.to_numpy()[idx]
    for c in ["N", "S", "V", "F", "X"]:
        m = a == c
        axes[0].scatter(P[m, 0], P[m, 1], s=3, alpha=0.5, color=colors[c], label=c)
    axes[0].legend(markerscale=4, fontsize=8)
    axes[0].set_title("Classes des experts (évaluation seulement)")
    axes[1].scatter(P[:, 0], P[:, 1], s=3, alpha=0.5, c=cm.labels_[idx], cmap="tab10")
    axes[1].set_title(f"Groupes K-means (k = {cm.k}), trouvés sans labels")
    for ax in axes:
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(o / "projection_groupes_vs_classes.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------- 13
def _fit_eval(name, Xtr, ytr, Xte, yte, aami_te, strict_te):
    from src.evaluate import compute_metrics, fit_predict
    p, s, t, _ = fit_predict(name, Xtr, ytr, Xte)
    m = compute_metrics(yte, p, s, aami_te)
    ms = compute_metrics(yte[strict_te], p[strict_te], None if s is None else s[strict_te], aami_te[strict_te])
    return m, ms, t


def step13(detector, chosen_k):
    from src.evaluate import compute_metrics
    from src.feature_sets import load_annotated
    from src.unsupervised import ClusterModel, pseudo_labels_from_clusters
    o = out(13)
    ds1 = detected_dataset("DS1", detector)
    ds2 = detected_dataset("DS2", detector)
    feats = feature_cols(ds1)
    X1, X2 = ds1[feats].to_numpy(float), ds2[feats].to_numpy(float)

    # ensemble d'évaluation commun : battements de DS2 détectés ET appariés à un N/S/V/F
    ev = ds2.label.to_numpy() >= 0
    y2 = ds2.label.to_numpy()[ev]
    a2 = ds2.aami.to_numpy()[ev]
    strict = ds2.record.astype(str).isin(DS2_STRICT).to_numpy()[ev]

    # pseudo-labels sur DS1 (aucun label expert)
    pseudo, agreement, unsup_rows = {}, [], []
    y1_expert = ds1.label.to_numpy()
    for method, k in chosen_k.items():
        cm = ClusterModel(method, k if k else 4).fit(X1)
        pl = pseudo_labels_from_clusters(ds1.record.to_numpy(), cm.labels_)
        pseudo[method] = pl
        m1 = y1_expert >= 0
        agr = compute_metrics(y1_expert[m1], pl[m1], None, ds1.aami.to_numpy()[m1])
        agr.update(methode=method, k=k, part_pseudo_anormal=float(pl.mean()))
        agreement.append(agr)
        # analyse 100 % non supervisée sur DS2 : groupes appris sur DS1, règle appliquée sur DS2
        cl2 = cm.predict(X2)
        pl2 = pseudo_labels_from_clusters(ds2.record.to_numpy(), cl2)[ev]
        for subset, mask in [("DS2", np.ones_like(y2, bool)), ("DS2 strict", strict)]:
            r = compute_metrics(y2[mask], pl2[mask], None, a2[mask])
            r.update(methode=f"{method} sans apprentissage supervisé", protocole=subset)
            unsup_rows.append(r)
    pd.DataFrame(agreement).to_csv(o / "accord_pseudo_labels_experts_ds1.csv", index=False)
    pd.DataFrame(unsup_rows).to_csv(o / "detection_anomalies_non_supervisee_ds2.csv", index=False)

    # entraînements : même classifieur, mêmes patients
    p1_ds1 = load_annotated("DS1", DATA)
    configs = {
        "A. pics annotés + labels experts (prototype 1)": (p1_ds1[feature_cols(p1_ds1)].to_numpy(float),
                                                          p1_ds1.label.to_numpy()),
        "B. pics détectés + labels experts": (X1[y1_expert >= 0], y1_expert[y1_expert >= 0]),
    }
    for method in pseudo:
        configs[f"C. pics détectés + pseudo-labels {method}"] = (X1, pseudo[method])
    rows = []
    for cfg, (Xtr, ytr) in configs.items():
        for name in MODELS:
            m, ms, t = _fit_eval(name, Xtr, ytr, X2[ev], y2, a2, strict)
            for prot, met in [("DS2", m), ("DS2 strict", ms)]:
                met.update(configuration=cfg, model=name, protocole=prot, train_time_s=round(t, 1))
                rows.append(met)
            print(f"{cfg[:48]:48s} {name:6s} F1={m['f1']:.3f} strict={ms['f1']:.3f} "
                  f"S={m['recall_S']:.2f} V={m['recall_V']:.2f}", flush=True)
            pd.DataFrame(rows).to_csv(o / "comparaison_labels_ds2.csv", index=False)
    _figure_comparaison(pd.DataFrame(rows), o)


def _figure_comparaison(df, o):
    import matplotlib.pyplot as plt
    d = df[df.protocole == "DS2 strict"].pivot(index="model", columns="configuration", values="f1")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    d.plot.bar(ax=ax, rot=0, colormap="tab10")
    ax.set_ylabel("F1 sur DS2 strict")
    ax.set_title("Labels experts contre labels issus du clustering (mêmes battements détectés)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(o / "comparaison_labels_f1.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------- 14
def step14():
    """Classification supervisée finale (points 5-6) : 5 modèles + vote + stacking, jeux 15 et 37."""
    from sklearn.model_selection import GroupKFold

    from src.ensemble import build_ensemble
    from src.evaluate import compute_metrics, fit_predict, model_scores
    from src.feature_sets import columns_for, load_annotated
    o = out(14)
    ds1, ds2 = load_annotated("DS1", DATA), load_annotated("DS2", DATA)
    y, y2 = ds1.label.to_numpy(), ds2.label.to_numpy()
    a1, a2 = ds1.aami.to_numpy(), ds2.aami.to_numpy()
    groups = ds1.record.astype(str).map(patient_id).to_numpy()
    strict = ds2.record.astype(str).isin(DS2_STRICT).to_numpy()
    folds = list(GroupKFold(5).split(ds1, y, groups))
    rows = []
    for fset in ["lit15", "all37"]:
        cols = columns_for(ds1, fset)
        X, X2 = ds1[cols].to_numpy(float), ds2[cols].to_numpy(float)
        for name in MODELS + ["vote", "stacking"]:
            t = time.time()
            pred, score, f1s = np.zeros(len(y), int), np.zeros(len(y)), []
            for tr, va in folds:
                if name in MODELS:
                    p, s_, _, _ = fit_predict(name, X[tr], y[tr], X[va])
                else:
                    m = build_ensemble(name, y[tr], groups[tr]).fit(X[tr], y[tr])
                    p, s_ = m.predict(X[va]), model_scores(m, X[va])
                pred[va], score[va] = p, s_ if s_ is not None else 0
                f1s.append(compute_metrics(y[va], p, None, a1[va])["f1"])
            cv = compute_metrics(y, pred, score, a1)
            cv.update(features=fset, model=name, protocole="CV DS1",
                      f1_mean_folds=float(np.mean(f1s)), f1_std_folds=float(np.std(f1s)))
            rows.append(cv)
            if name in MODELS:
                p2, s2, _, _ = fit_predict(name, X, y, X2)
            else:
                m = build_ensemble(name, y, groups).fit(X, y)
                p2, s2 = m.predict(X2), model_scores(m, X2)
            for prot, mask in [("DS2", np.ones(len(y2), bool)), ("DS2 strict", strict)]:
                r = compute_metrics(y2[mask], p2[mask], None if s2 is None else s2[mask], a2[mask])
                r.update(features=fset, model=name, protocole=prot)
                rows.append(r)
            print(f"{fset} {name:8s} CV F1 moyen={cv['f1_mean_folds']:.3f}±{cv['f1_std_folds']:.3f} "
                  f"DS2 strict F1={rows[-1]['f1']:.3f} S={rows[-1]['recall_S']:.2f} ({time.time() - t:.0f} s)",
                  flush=True)
            pd.DataFrame(rows).to_csv(o / "classification_finale.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", type=int, default=[11, 12, 13, 14])
    ap.add_argument("--features", choices=["all37", "lit15"], default="all37")
    args = ap.parse_args()
    global FEATURE_SET
    FEATURE_SET = args.features
    det_file = Path("outputs/etape11/detecteur_retenu.json")
    k_file = Path("outputs/etape12/k_retenu.json")
    if 11 in args.steps:
        step11()
    detector = json.loads(det_file.read_text())["detector"]
    if 12 in args.steps:
        step12(detector)
    if 13 in args.steps:
        k = json.loads(k_file.read_text())
        step13(detector, {m: k[m] for m in ["kmeans", "cah", "dbscan"]})
    if 14 in args.steps:
        step14()


if __name__ == "__main__":
    main()
