"""Variables cliniques (onde P, PR, gabarits) et verdict par ECG."""
import numpy as np
import pandas as pd


def _fake_segmented(n=40, fs=360, shift_p=False):
    from types import SimpleNamespace
    time = np.arange(int(-0.25 * fs), int(0.45 * fs)) / fs
    beat = 1.0 * np.exp(-(time / 0.012) ** 2) + 0.15 * np.exp(-((time + 0.16) / 0.02) ** 2)
    beats = np.tile(beat, (n, 1))
    if shift_p:
        beats[-1] = 1.0 * np.exp(-(time / 0.012) ** 2) + 0.15 * np.exp(-((time + 0.08) / 0.02) ** 2)
    return SimpleNamespace(beats_mv=beats, time=time, labels=np.zeros(n))


def test_clinical_features_values():
    from src.clinical_features import CLINICAL_COLUMNS, extract_clinical_features
    f = extract_clinical_features(_fake_segmented(shift_p=True))
    assert list(f.columns) == CLINICAL_COLUMNS and len(f) == 40
    assert abs(f.pr_ms.iloc[0] - 160) < 6          # onde P 160 ms avant R
    assert abs(f.p_amp_mv.iloc[0] - 0.15) < 0.02
    assert f.pr_ms.iloc[-1] < 100                    # PR court
    assert f.p_template_corr.iloc[-1] < f.p_template_corr.iloc[0]
    assert np.allclose(f.qrs_template_corr, 1, atol=1e-2)


def test_clin44_columns():
    from src.feature_sets import CLINICAL7, columns_for
    from src.models import feature_columns
    cols37 = [f"f{i}" for i in range(37)]
    df = pd.DataFrame(np.zeros((2, 37 + len(CLINICAL7))), columns=cols37 + CLINICAL7)
    df["record"], df["label"] = "100", 0
    import src.feature_sets as fs
    orig = fs.p1_columns
    fs.p1_columns = lambda d: cols37
    try:
        assert columns_for(df, "clin44") == cols37 + CLINICAL7
    finally:
        fs.p1_columns = orig


def test_verdict_levels():
    from src.record_verdict import summarize_record, reference_label, choose_alert_threshold
    hour = 3600.0
    p = pd.DataFrame({"prediction": [0] * 4000})
    assert summarize_record(p, hour, 150)["level"] == 0
    p.loc[:9, "prediction"] = 1
    assert summarize_record(p, hour, 150)["level"] == 1
    p.loc[:499, "prediction"] = 1
    v = summarize_record(p, hour, 150)
    assert v["level"] == 2 and v["ecg_abnormal"] == 1 and round(v["abnormal_per_hour"]) == 500
    assert reference_label(30, hour) == 1 and reference_label(29, hour) == 0
    t, _ = choose_alert_threshold([5, 20, 400, 900], [0, 0, 1, 1])
    assert 20 <= t <= 400


def test_main_parser_options():
    from main import build_parser
    a = build_parser().parse_args(["--feature-set", "clin44", "--alert-per-hour", "100"])
    assert a.feature_set == "clin44" and a.alert_per_hour == 100


def test_default_feature_set_is_clin44():
    from main import build_parser, default_feature_set
    p = build_parser()
    assert default_feature_set(p.parse_args([])) == "clin44"
    assert default_feature_set(p.parse_args(["--lead", "both"])) == "all37"
    assert default_feature_set(p.parse_args(["--feature-set", "all37"])) == "all37"
