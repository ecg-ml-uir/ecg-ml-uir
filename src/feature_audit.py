"""Audit descriptif DS1 et hypothèses de sous-ensembles fixées a priori."""
import numpy as np
import pandas as pd

RR_RELATIVE = ["rr_prev_next_ratio", "rr_prev_local_ratio", "rr_next_local_ratio", "rr_prev_mean_ratio"]
MORPHO = ["qrs_peak_abs_mv", "qrs_peak_to_peak_mv", "qrs_half_width_ms", "qrs_area_mv_s", "qrs_rising_slope", "qrs_falling_slope"]


def candidates(columns):
    """Aucune consultation des labels ou des corrélations globales pour définir ces candidats."""
    from src.pipeline import family_of
    columns = list(columns)
    rel = [c for c in columns if c in RR_RELATIVE]
    morph = [c for c in columns if family_of(c) == "morpho"]
    # Trois ratios clos par famille : un rapport est déterminé par les deux autres.
    redundant = ("_energy", "_psd_high_ratio", "_stft_high_ratio", "_cwt_high_ratio", "_dwt_d2_ratio")
    return {
        "reference": columns,
        "sans_dependances": [c for c in columns if not c.endswith(redundant)],
        "rr_relatifs_qrs": rel + morph,
        "rr_relatifs_qrs_welch": rel + morph + [c for c in columns if c.endswith(("_psd_low_ratio", "_psd_mid_ratio", "_spectral_centroid_hz", "_spectral_entropy"))],
        "rr_relatifs_qrs_temporel": rel + morph + [c for c in columns if c.endswith(("_stft_temporal_cv", "_cwt_temporal_cv"))],
    }


def describe_ds1(df, columns, out):
    from pathlib import Path
    from src.data_loader import patient_id
    from src.pipeline import family_of
    import matplotlib.pyplot as plt
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    x = df[columns].replace([np.inf, -np.inf], np.nan)
    # Descriptif uniquement, non utilisé comme filtre appris sur toute DS1.
    groups = df.record.map(patient_id)
    desc = pd.DataFrame({"family": [family_of(c) for c in columns], "feature": columns,
                         "missing_fraction": x.isna().mean().values, "unique": x.nunique().values,
                         "dominant_fraction": [s.value_counts(normalize=True).max() if s.notna().any() else np.nan for _, s in x.items()],
                         "std": x.std().values, "iqr": (x.quantile(.75)-x.quantile(.25)).values})
    desc["quasi_constant"] = (desc["dominant_fraction"] >= .99) | (desc["unique"] <= 1)
    patient_medians = x.groupby(groups).median()
    desc["patient_median_iqr"] = (patient_medians.quantile(.75)-patient_medians.quantile(.25)).values
    desc["patient_iqr_over_global_iqr"] = desc.patient_median_iqr / desc.iqr.replace(0, np.nan)
    desc.to_csv(out/"audit_empirique.csv", index=False)
    x.groupby(df.aami).agg(["median", "mean", "std", "count"]).to_csv(out/"distributions_classes.csv")
    patient_medians.to_csv(out/"medianes_patients.csv")
    corr = x.corr(); corr.to_csv(out/"correlations.csv")
    pairs = [(a,b,corr.loc[a,b]) for i,a in enumerate(columns) for b in columns[i+1:] if abs(corr.loc[a,b]) >= .9]
    pd.DataFrame(pairs, columns=["feature_a","feature_b","pearson"]).to_csv(out/"paires_correlees.csv",index=False)
    fig, ax = plt.subplots(figsize=(12,10)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(columns)),[c.replace("lead1_","") for c in columns],rotation=90,fontsize=6)
    ax.set_yticks(range(len(columns)),[c.replace("lead1_","") for c in columns],fontsize=6)
    fig.colorbar(im,ax=ax); ax.set_title("Corrélations DS1 — descriptif"); fig.tight_layout(); fig.savefig(out/"correlations.png",dpi=150); plt.close(fig)
    # Boxplots comparables en unités natives par feature; afficher les quantiles, pas les valeurs extrêmes.
    fig, axes=plt.subplots(8,5,figsize=(16,20))
    for ax,c in zip(axes.flat,columns):
        vals=[x.loc[df.aami==a,c].dropna() for a in "NSVF"]
        ax.boxplot(vals,showfliers=False); ax.set_xticks(range(1,5),"NSVF");ax.set_title(c.replace("lead1_",""),fontsize=8)
    for ax in list(axes.flat)[len(columns):]:ax.axis("off")
    fig.tight_layout();fig.savefig(out/"distributions_classes.png",dpi=140);plt.close(fig)
    return desc


def feature_decision_table(columns, chosen, audit_path=None):
    """Jointure du lexique audité avec la décision empirique, sans apprendre sur DS2."""
    from pathlib import Path
    audit_path=Path(audit_path) if audit_path else Path(__file__).resolve().parents[1]/"docs"/"AUDIT_FEATURES.md"
    lookup={}
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| "):
            values=[v.strip() for v in line.strip("|").split("|")]
            if len(values)==7:
                lookup[values[0]]=values[1:]
    result=[]
    for c in columns:
        formula,unit,phys,limit,robust,proposal=lookup[c]
        result.append(dict(feature=c,ancienne="présente",nouvelle="conservée" if c in chosen else "retirée",
                           formule=formula,unite=unit,justification_scientifique=phys,limites=limit,
                           bruit_patient_cout=robust,proposition_avant_cv=proposal,
                           justification_decision="Candidat admissible choisi sur DS1 ; conservation non synonyme d'utilité isolée." if c in chosen else "Non retenue dans le candidat choisi sur DS1."))
    return pd.DataFrame(result)
