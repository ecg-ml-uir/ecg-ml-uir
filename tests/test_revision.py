import numpy as np
import pandas as pd
from main import build_parser
from revision import choose
from src.models import MODEL_NAMES, BASELINE_MODEL
from src.feature_audit import candidates
from src.evaluate import cross_validate_ds1
from src.pipeline import run_configuration

def test_model_registry_and_defaults():
    assert MODEL_NAMES == ["logreg","knn","svm","rf","xgb"]
    assert BASELINE_MODEL == "logreg"
    args = build_parser().parse_args([])
    assert args.model == ["logreg"]
    assert not args.final_test

def test_candidates_redundancy_and_morphology():
    cols = ["rr_prev", "rr_prev_local_ratio", "lead1_energy", "lead1_qrs_area_mv_s",
            "lead1_psd_low_ratio", "lead1_psd_high_ratio", "lead1_stft_temporal_cv"]
    groups = candidates(cols)
    assert groups["reference"] == cols
    assert "lead1_energy" not in groups["sans_dependances"]
    assert set(groups["rr_relatifs_qrs"]) == {"rr_prev_local_ratio","lead1_qrs_area_mv_s"}
    assert all(set(x).issubset(cols) for x in groups.values())

def test_rule_stability_and_guardrails():
    def row(name, f1, std, dim, recall=.8):
        return dict(config=name, f1_mean_folds=f1, f1_std_folds=std, dimension=dim,
                    precision=.8,recall_S=.8,recall_V=.8,recall_F=recall)
    table=pd.DataFrame([row("ref",.70,.1,37), row("stable",.705,.09,20), row("small",.80,.07,3,.5)])
    assert choose(table,table.iloc[:1]).config=="stable"

def test_group_detail():
    rng=np.random.default_rng(7)
    df=pd.DataFrame({"record":np.repeat(["100","101","103","105","106"],20),
        "label":np.tile([0,1],50), "aami":np.tile(["N","V"],50), "rr_prev":rng.normal(size=100)})
    result, scores, folds, patients, selected = cross_validate_ds1(df,["rr_prev"],["logreg"],return_details=True,verbose=False)
    assert len(folds)==5 and folds.n_validation.sum()==100
    assert len(patients)==5 and len(scores["logreg"])==100
    assert np.isclose(result.f1_std_folds.iloc[0],folds.f1.std(ddof=0))
    assert np.isclose(result.f1_mean_folds.iloc[0],folds.f1.mean())
    assert selected.empty

def test_cv_only_does_not_load_ds2(monkeypatch):
    def load(split,*args,**kwargs):
        assert split=="DS1"
        return pd.DataFrame({"record":["100"],"label":[0],"aami":["N"],"rr_prev":[1.]})
    monkeypatch.setattr("src.pipeline.load_or_build",load)
    monkeypatch.setattr("src.evaluate.cross_validate_ds1",lambda *a,**k:(pd.DataFrame({"model":["logreg"],"f1":[.5]}),{}))
    out=run_configuration("test",verbose=False)
    assert list(out.protocole)==["CV DS1"]

def test_complete_scientific_audit():
    from pathlib import Path
    from src.feature_audit import feature_decision_table
    lines=(Path(__file__).resolve().parents[1]/"docs"/"AUDIT_FEATURES.md").read_text(encoding="utf-8").splitlines()
    names=[l.split("|")[1].strip() for l in lines if l.startswith(("| rr_", "| lead1_"))]
    assert len(names)==37 and len(set(names))==37
    tab=feature_decision_table(names,names[:-1])
    assert tab.nouvelle.eq("conservée").sum()==36
    assert tab.justification_scientifique.notna().all()

def test_fixed_patient_assignment():
    df=pd.DataFrame({"record":np.repeat(["100","101","103","105","106"],20),
        "label":np.tile([0,1],50),"aami":np.tile(["N","V"],50),"rr_prev":np.tile([0.,1.],50)})
    assignment={"100":5,"101":4,"103":3,"105":2,"106":1}
    _,_,folds,_,_=cross_validate_ds1(df,["rr_prev"],["logreg"],verbose=False,return_details=True,fold_assignment=assignment)
    assert folds.sort_values("fold").patients.tolist()==["106","105","103","101","100"]
