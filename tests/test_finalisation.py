"""Tests de bout en bout sans données externes, sur ECG synthétiques."""
import numpy as np
import pandas as pd
import pytest
from src.event_metrics import event_counts, summarize
from src.signal_features import detected_features, annotate_detected
from src.inference import resample_signal, select_lead, predict_signal, save_artifact, load_artifact
from src.unified import fit_model
from src.reduction import make_reducer
from src.rpeak import match_peaks

def signal(fs=360):
    t=np.arange(12*fs)/fs
    x=np.zeros(len(t))
    for p in np.arange(.5,11.5,.8):
        x += np.exp(-((t-p)/.012)**2)+.2*np.exp(-((t-p-.25)/.05)**2)
    return x

def test_event_counts_includes_missed_and_false_alarms():
    c=event_counts([100,300,900],[1,1,1],[100,300,600,1200],["V","N","A","Q"],360)
    assert (c["tp"],c["fp"],c["fn"])==(1,2,1)
    assert c["missed_abnormal"]==1
    assert c["det_fp"]==1
    assert summarize([c])["f1"]==pytest.approx(.4)

def test_unmatched_alert_and_q_not_confused():
    c=event_counts([100,300],[1,1],[100,300],["Q","V"],360)
    assert (c["tp"],c["fp"],c["fn"])==(1,0,0)

def test_match_no_pairs_indices():
    a,b=match_peaks([1],[1000],360)
    assert a.dtype.kind==b.dtype.kind=="i" and len(a)==len(b)==0

def test_detected_features_independent_of_annotations():
    df,peaks=detected_features(signal(),360,"pan_tompkins",{"norm":"minmax"})
    assert len(df)>8 and len(peaks)>=len(df) and "label" not in df
    assert len(df.columns)==39
    labeled=annotate_detected(df,df["sample"],np.repeat("N",len(df)),360)
    assert labeled.label.eq(0).all() and df.equals(labeled[df.columns])

def test_two_leads():
    x=signal()
    df,_=detected_features(np.column_stack([x,.5*x]),360,"pan_tompkins")
    assert len(df.columns)==68
    assert "lead2_qrs_peak_abs_mv" in df

def test_external_resample_and_lead():
    x=np.arange(2570,dtype=float)
    assert len(resample_signal(x,257))==3600
    matrix=np.column_stack([x,x*2,x*3])
    assert np.array_equal(select_lead(matrix,["I","II","V1"],"MLII"),x*2)
    with pytest.raises(ValueError):select_lead(matrix,["I","II","V1"],"both")

def test_model_roundtrip_without_annotations(tmp_path):
    x=signal()
    df,_=detected_features(x,360,"pan_tompkins")
    cols=["rr_prev","lead1_energy"]
    y=np.arange(len(df))%2
    clf=fit_model("logreg",df[cols].to_numpy(),y,np.arange(len(df)),make_reducer("pca",1))
    from src.pipeline import full_options
    prep,seg=full_options()
    path=tmp_path/"model.joblib"
    save_artifact(path,clf,cols,"MLII",prep,seg,"all37","pan_tompkins",None,{"model":"logreg"})
    pred,_=predict_signal(load_artifact(path),x,360)
    assert len(pred)==len(df) and set(pred.prediction)<=set([0,1])
    assert np.isfinite(pred.score).all()

def test_external_no_fit(monkeypatch,tmp_path):
    import src.inference as inf
    (tmp_path/"RECORDS").write_text("a\nb\n")
    c=event_counts([100],[1],[100],["V"],360)
    monkeypatch.setattr(inf,"assess_record",lambda *args:c)
    artifact={"training":{"model":"rf","training":"MIT-BIH DS1"},"detector":"pan_tompkins","fs":360}
    res=inf.external_evaluation(artifact,tmp_path,tmp_path/"out")
    assert res.iloc[0].tp==2 and res.iloc[0].f1==1


def test_grouped_patient_bootstrap(tmp_path):
    from src.patient_summary import patient_summary
    from src.event_metrics import summarize
    root=tmp_path
    counts=event_counts([100],[1],[100],["V"],360)
    counts.update(raw_det_tp=1,raw_det_fp=0,raw_det_fn=0)
    names=["a","b","c"]
    for name,patient in zip(names,[1,1,2]):
        (root/f"{name}.hea").write_text(f"# patient {patient}\n")
    df=pd.DataFrame([dict(summarize([counts]),record=r) for r in names])
    result=patient_summary(df,root,root,replicates=20)
    assert result["patients"]==2
    assert result["f1_ci95_low"]==result["f1_ci95_high"]==1


def test_cli_options_passed_to_unified(monkeypatch,tmp_path):
    from main import main
    calls={}
    def fake(*args,**kwargs):
        calls.update(kwargs)
        return pd.DataFrame([{"model":"vote","protocole":"CV DS1","f1":.5}])
    monkeypatch.setattr("src.unified.run",fake)
    main(["--peaks","nk_neurokit","--labels","dbscan","--norm","minmax","--lead","both",
          "--dim-red","pca","--k","5","--model","vote","--balance","smote",
          "--min-recall",".8","--no-cache","--dominant-share",".2","--output-dir",str(tmp_path)])
    assert calls["preprocessing"]["norm"]=="minmax"
    assert calls["lead"]=="both" and calls["balance"]=="smote"
    assert calls["min_recall"]==.8 and not calls["use_cache"] and calls["dominant_share"]==.2


def test_vote_with_reducer():
    from src.ensemble import SoftVote
    rng=np.random.default_rng(1)
    X=rng.normal(size=(100,4));y=(X[:,0]>0).astype(int)
    model=SoftVote(models=("logreg","rf"),reducer=make_reducer("pca",2),balance="none").fit(X,y)
    assert model.predict_proba(X).shape==(100,2)
    assert all(p.named_steps["reduce"].n_components_==2 for p in model.pipes_)
