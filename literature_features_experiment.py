"""Révision du nombre de features à partir de la littérature (DS1 uniquement).

1. Reconstruit DS1 avec les 37 features + les variables de la littérature
   (onde T, morphologie façon de Chazal, RR suivant normalisé).
2. Évalue chaque jeu candidat (src/literature_features.candidate_sets) en validation
   croisée par patient sur DS1 (GroupKFold, 5 plis). DS2 n'est PAS utilisé.
3. Applique la règle de décision fixée avant les résultats :
   - garde-fous : F1 moyen des plis, recall S, recall V, recall F à moins de 0,05 de la référence (37) ;
   - parmi les admissibles, meilleur F1 moyen ; à 0,01 près, on préfère la plus faible
     dispersion entre plis, puis la plus petite dimension.

Usage :  python literature_features_experiment.py
Sorties : outputs/literature/
"""

import contextlib
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data_loader import DS1
from src.evaluate import cross_validate_ds1
from src.literature_features import candidate_sets
from src.models import feature_columns

DATA_DIR = "data/mitdb"
OUT = Path("outputs/literature")
MODELS = ["logreg", "svm", "rf", "xgb"]
DECISION_MODEL = "xgb"
TOL_GUARD = 0.05
TOL_TIE = 0.01


def one_record(record):
    from src.dataset import build_record_dataset
    from src.features import extract_all_features
    from src.literature_features import extract_literature_features
    from src.pipeline import full_options
    from src.preprocessing import prepare_record
    from src.segmentation import segment_record

    prep, seg = full_options()
    with contextlib.redirect_stdout(io.StringIO()):
        rec, processed = prepare_record(DATA_DIR, str(record), "MLII", **prep)
        segmented = segment_record(rec, processed, **seg)
        base = extract_all_features(segmented)
        extra = extract_literature_features(segmented)
        return build_record_dataset(str(record), segmented, pd.concat([base, extra], axis=1))


def build_ds1():
    path = OUT / "ds1_literature.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"record": str})
    t = time.time()
    parts = Parallel(n_jobs=-1)(delayed(one_record)(r) for r in DS1)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(path, index=False)
    print(f"DS1 : {len(df)} battements, {df.shape[1]} colonnes ({time.time() - t:.0f} s)", flush=True)
    return df


def decide(summary):
    """Règle fixée d'avance, appliquée au modèle de décision."""
    d = summary[summary.model == DECISION_MODEL].set_index("config")
    ref = d.loc["reference_37"]
    ok = d[(d.f1_mean_folds >= ref.f1_mean_folds - TOL_GUARD)
           & (d.recall_S >= ref.recall_S - TOL_GUARD)
           & (d.recall_V >= ref.recall_V - TOL_GUARD)
           & (d.recall_F >= ref.recall_F - TOL_GUARD)]
    best = ok.f1_mean_folds.max()
    close = ok[ok.f1_mean_folds >= best - TOL_TIE].sort_values(["f1_std_folds", "dimension"])
    return d.assign(admissible=d.index.isin(ok.index)), close.index[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds1 = build_ds1()
    from src.literature_features import extract_literature_features  # noqa: F401 (documentation)
    lit_cols = {"rr_next_mean_ratio", "t_amp_mv", "t_abs_mv", "t_latency_ms", "t_area_mv_s"} | \
        {c for c in ds1.columns if c.startswith(("qrs_s", "t_s"))}
    reference = [c for c in feature_columns(ds1) if c not in lit_cols]
    assert len(reference) == 37, len(reference)
    sets = candidate_sets(reference)
    pd.DataFrame([{"config": k, "dimension": len(v[0]), "source": v[1], "features": " ".join(v[0])}
                  for k, v in sets.items()]).to_csv(OUT / "jeux_candidats.csv", index=False)

    rows = []
    for name, (cols, source) in sets.items():
        missing = [c for c in cols if c not in ds1.columns]
        if missing:
            raise KeyError(f"{name} : colonnes absentes {missing}")
        t = time.time()
        res, _ = cross_validate_ds1(ds1, cols, MODELS, verbose=False)
        res.insert(0, "config", name)
        res.insert(1, "dimension", len(cols))
        rows.append(res)
        x = res.set_index("model").loc[DECISION_MODEL]
        print(f"{name:20s} d={len(cols):2d}  XGB F1 moyen={x.f1_mean_folds:.3f} ±{x.f1_std_folds:.3f}  "
              f"S={x.recall_S:.2f} V={x.recall_V:.2f} F={x.recall_F:.2f}  ({time.time() - t:.0f} s)", flush=True)
        pd.concat(rows).to_csv(OUT / "cv_ds1_jeux.csv", index=False)

    summary = pd.concat(rows, ignore_index=True)
    table, chosen = decide(summary)
    table.to_csv(OUT / "decision_xgb.csv")
    print("\nJeu retenu sur DS1 :", chosen, f"({sets[chosen][1]})")
    (OUT / "choix.txt").write_text(f"{chosen}\n{' '.join(sets[chosen][0])}\n")


if __name__ == "__main__":
    main()
