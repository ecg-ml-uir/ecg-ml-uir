"""Jeux de variables du projet et datasets « pics annotés » qui les contiennent.

- all37 : les 37 variables du prototype 1 (familles rythme, statistiques, QRS, Welch, DWT, STFT, CWT).
- lit15 : jeu retenu après la revue de la littérature (docs/FEATURES_LITTERATURE.md) :
          4 RR + 4 RR normalisés + 5 mesures du QRS + amplitude de l'onde T + 1 ondelette.
- clin44 : les 37 variables + 7 variables cliniques (onde P, intervalle PR, gabarits du patient,
          onde T et délai R-T) : src/clinical_features.py.
"""
import contextlib
import io
from pathlib import Path

import pandas as pd

from src.literature_features import QRS5, RR_ABS, RR_REL

LIT15 = RR_ABS + RR_REL + QRS5 + ["t_amp_mv", "lead1_dwt_d3_ratio"]
DEFAULT_SET = "lit15"
from src.clinical_features import CLINICAL_COLUMNS

CLINICAL7 = CLINICAL_COLUMNS + ["t_amp_mv", "t_latency_ms"]
FEATURE_SETS = ["all37", "lit15", "clin44"]
LITERATURE_EXTRA = {"rr_next_mean_ratio", "t_amp_mv", "t_abs_mv", "t_latency_ms", "t_area_mv_s",
                    *CLINICAL_COLUMNS}


def p1_columns(df):
    """Les 37 variables du prototype 1 présentes dans un tableau."""
    from src.models import feature_columns
    return [c for c in feature_columns(df)
            if c not in LITERATURE_EXTRA and c != "ann_sample" and not c.startswith(("qrs_s", "t_s"))]


def columns_for(df, feature_set=DEFAULT_SET):
    if feature_set == "all37":
        cols = p1_columns(df)
        if len(cols) not in (37, 66):
            raise ValueError(f"37 (une dérivation) ou 66 (deux) variables attendues, {len(cols)} trouvées")
        return cols
    if feature_set == "lit15":
        missing = [c for c in LIT15 if c not in df.columns]
        if missing:
            raise KeyError(f"Variables absentes du tableau : {missing}")
        return list(LIT15)
    if feature_set == "clin44":
        missing = [c for c in CLINICAL7 if c not in df.columns]
        if missing:
            raise KeyError(f"Variables absentes du tableau : {missing}")
        return columns_for(df, "all37") + CLINICAL7
    raise ValueError(f"Jeu de variables inconnu : {feature_set} (all37, lit15 ou clin44)")


def _annotated_record(record, data_dir, lead="MLII", preprocessing=None, segmentation=None):
    from src.dataset import build_record_dataset
    from src.features import extract_all_features
    from src.literature_features import extract_literature_features
    from src.pipeline import full_options
    from src.preprocessing import prepare_record
    from src.segmentation import segment_record
    prep, seg = full_options(preprocessing, segmentation)
    with contextlib.redirect_stdout(io.StringIO()):
        rec, processed = prepare_record(data_dir, str(record), lead, **prep)
        segmented = segment_record(rec, processed, **seg)
        feats = pd.concat([extract_all_features(segmented), extract_literature_features(segmented)], axis=1)
        return build_record_dataset(str(record), segmented, feats)


def load_annotated(split, data_dir="data/mitdb", cache_dir="outputs/cache", n_jobs=-1):
    """Dataset du prototype 1 (pics annotés, configuration par défaut) + variables de la littérature."""
    from joblib import Parallel, delayed

    from src.data_loader import DS1, DS2
    path = Path(cache_dir) / f"annotated_lit_{split}.csv.gz"
    if path.exists():
        return pd.read_csv(path, dtype={"record": str})
    path.parent.mkdir(parents=True, exist_ok=True)
    records = {"DS1": DS1, "DS2": DS2}[split]
    parts = Parallel(n_jobs=n_jobs)(delayed(_annotated_record)(r, data_dir) for r in records)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(path, index=False)
    return df
