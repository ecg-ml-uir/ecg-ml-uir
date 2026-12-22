"""Agrégation INCART par patient et bootstrap groupé (pas par battement)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from src.event_metrics import summarize

COUNTS = ["tp","fn","fp","det_tp","det_fn","det_fp","n_ref","n_pred",
          "missed_abnormal","false_unmatched_alerts","n_S","tp_S","n_V","tp_V","n_F","tp_F",
          "raw_det_tp","raw_det_fn","raw_det_fp"]


def patient_summary(per, root, dest, replicates=2000):
    """Retourne None si la provenance patient n'est pas explicitement disponible."""
    root,dest=Path(root),Path(dest)
    ids=[]
    for record in per.record:
        path=root/f"{record}.hea"
        if not path.exists():
            return None
        header=path.read_text(errors="replace")
        match=re.search(r"^#\s*patient\s+(\d+)\s*$",header,re.M|re.I)
        if match is None:
            return None
        ids.append(match.group(1))
    df=per.assign(patient=ids)
    counts=df.groupby("patient")[COUNTS].sum()
    by_patient=pd.DataFrame([dict(summarize([r.to_dict()]),patient=p,records=int((df.patient==p).sum()))
                             for p,r in counts.iterrows()])
    by_patient.to_csv(dest/"par_patient.csv",index=False)
    # Chaque rééchantillonnage tire 32 patients avec remise, tous leurs ECG restent ensemble.
    vals=counts[["tp","fp","fn"]].to_numpy(float)
    rng=np.random.default_rng(42)
    draws=vals[rng.integers(0,len(vals),(replicates,len(vals)))].sum(axis=1)
    tp,fp,fn=draws.T
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.full(len(tp),np.nan),where=(2*tp+fp+fn)>0)
    pr=np.divide(tp,tp+fp,out=np.full(len(tp),np.nan),where=(tp+fp)>0)
    rec=np.divide(tp,tp+fn,out=np.full(len(tp),np.nan),where=(tp+fn)>0)
    out=dict(patients=len(vals),bootstrap_replicates=replicates,seed=42)
    for metric,data in [("f1",f1),("precision",pr),("recall",rec)]:
        out[metric+"_ci95_low"],out[metric+"_ci95_high"]=np.nanpercentile(data,[2.5,97.5])
    pd.DataFrame([out]).to_csv(dest/"bootstrap_patients.csv",index=False)
    return out
