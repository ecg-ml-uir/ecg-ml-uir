"""Étude de sensibilité DBSCAN : 5 plis par patient, DS1 uniquement.

La grille est déclarée à l'avance. Les labels experts servent à noter, jamais
à ajuster DBSCAN. Ne pas choisir les paramètres en regardant DS2 ou INCART.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from src.data_loader import patient_id
from src.unified import load_split, feature_names, fit_model, predict_model
from src.unsupervised import ClusterModel, pseudo_labels_from_clusters
from src.evaluate import compute_metrics

SHARES = (.05, .10, .15, .20, .25)
EPS_FACTORS = (.8, 1., 1.2)


def run(data_dir, jobs, output):
    ds = load_split("DS1", "nk_neurokit", data_dir, n_jobs=jobs)
    X = ds[feature_names(ds, "all37", "all")].to_numpy(float)
    groups = ds.record.astype(str).map(patient_id).to_numpy()
    y = ds.label.to_numpy()
    rows = []
    for fold,(tr,va) in enumerate(GroupKFold(5).split(X,y,groups),1):
        base = ClusterModel("dbscan").fit(X[tr])
        for factor in EPS_FACTORS:
            cm = base if factor == 1. else ClusterModel("dbscan", eps=base.eps*factor).fit(X[tr])
            for share in SHARES:
                yt = pseudo_labels_from_clusters(ds.record.to_numpy()[tr], cm.labels_, share)
                if len(np.unique(yt)) < 2:
                    rows.append(dict(fold=fold, eps_factor=factor, dominant_share=share,
                                     status="une seule classe", pseudo_share=float(yt.mean())))
                    continue
                model = fit_model("logreg",X[tr],yt,groups[tr])
                pred,scores = predict_model(model,X[va])
                known = y[va]>=0
                m=compute_metrics(y[va][known],pred[known],scores[known],ds.aami.to_numpy()[va][known])
                rows.append(dict(m,fold=fold, eps_factor=factor, eps=cm.eps, dominant_share=share,
                                 status="ok",pseudo_share=float(yt.mean())))
        print(f"pli {fold}/5",flush=True)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    detail=pd.DataFrame(rows)
    detail.to_csv(out/"pseudo_sensibilite_plis.csv",index=False)
    results=(detail[detail.status.eq("ok")].groupby(["eps_factor","dominant_share"])
             .agg(f1_mean=("f1","mean"),f1_sd=("f1","std"),recall_mean=("recall","mean"),
                  precision_mean=("precision","mean"),pseudo_share=("pseudo_share","mean"),n_folds=("fold","size"))
             .reset_index())
    results.to_csv(out/"pseudo_sensibilite_resume.csv",index=False)
    print(results.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",default="data/mitdb")
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--output-dir",default="outputs/finalisation")
    a=p.parse_args()
    run(a.data_dir,a.jobs,a.output_dir)
