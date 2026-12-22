"""Tests du prototype 3 et du pipeline unique (rapides, sans les données MIT-BIH)."""
import numpy as np
import pandas as pd
import pytest

from src.rpeak import detection_metrics, match_peaks, pan_tompkins
from src.unsupervised import ClusterModel, pseudo_labels_from_clusters, purity


def synthetic_ecg(fs=360, seconds=20, rr=0.8, seed=0):
    """ECG synthétique : un QRS gaussien étroit toutes les rr secondes + onde T + bruit."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    peaks = np.arange(0.5, seconds - 0.5, rr)
    x = np.zeros_like(t)
    for p in peaks:
        x += 1.2 * np.exp(-((t - p) / 0.012) ** 2)
        x += 0.25 * np.exp(-((t - p - 0.25) / 0.05) ** 2)
    x += 0.02 * rng.standard_normal(len(t))
    return x, np.round(peaks * fs).astype(int)


def test_pan_tompkins_finds_all_beats():
    fs = 360
    x, truth = synthetic_ecg(fs)
    det = pan_tompkins(x, fs)
    m = detection_metrics(det, truth, fs)
    assert m["se"] >= 0.98 and m["ppv"] >= 0.98
    assert abs(m["err_mean_ms"]) < 10


def test_match_peaks_is_one_to_one():
    ref = np.array([100, 400, 700])
    det = np.array([102, 105, 690, 2000])
    mr, md = match_peaks(det, ref, fs=360, tolerance_s=0.15)
    assert len(set(mr)) == len(mr) and len(set(md)) == len(md)
    m = detection_metrics(det, ref, 360)
    assert (m["tp"], m["fn"], m["fp"]) == (2, 1, 2)


def test_pseudo_labels_dominant_rule():
    records = np.array(["a"] * 10 + ["b"] * 10)
    clusters = np.array([0] * 9 + [1] + [1] * 8 + [0, -1])
    pl = pseudo_labels_from_clusters(records, clusters, dominant_share=0.15)
    assert pl[:9].sum() == 0 and pl[9] == 1      # groupe minoritaire de a -> anormal
    assert pl[10:18].sum() == 0                    # groupe dominant de b -> normal
    assert pl[19] == 1                             # bruit DBSCAN -> anormal


@pytest.mark.parametrize("method", ["kmeans", "cah", "dbscan"])
def test_cluster_model_predicts_new_points(method):
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 0.3, (300, 4)), rng.normal(4, 0.3, (60, 4))])
    cm = ClusterModel(method, k=2, sample_size=300, min_samples=10).fit(X)
    pred = cm.predict(X[:5])
    assert len(pred) == 5


def test_purity():
    assert purity(["N", "N", "V", "V"], [0, 0, 1, 1]) == 1.0
    assert purity(["N", "V", "N", "V"], [0, 0, 0, 0]) == 0.5


def test_main_parser_has_prototype3_options():
    from main import build_parser
    a = build_parser().parse_args(["--peaks", "nk_neurokit", "--labels", "dbscan", "--model", "vote"])
    assert (a.peaks, a.labels, a.model) == ("nk_neurokit", "dbscan", ["vote"])
    d = build_parser().parse_args([])
    assert (d.peaks, d.labels, d.feature_set) == ("annotated", "expert", "all37")


def test_feature_sets():
    from src.feature_sets import LIT15, columns_for
    df = pd.DataFrame(columns=["record", "label"] + LIT15)
    assert columns_for(df, "lit15") == LIT15
    with pytest.raises(ValueError):
        columns_for(df, "autre")
