"""Figures de l'étape 15 : onde P / intervalle PR, et verdict par ECG.

    python clinique_verdict_figures.py      (après record_verdict_study.py)
"""
import contextlib
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clinical_features import BASELINE_WINDOW, P_WINDOW, QRS_WINDOW, extract_clinical_features
from src.pipeline import full_options
from src.preprocessing import prepare_record
from src.segmentation import segment_record

OUT = Path("outputs/clinique")
NAVY, RED, GREEN, GREY = "#14213D", "#C8374B", "#16836B", "#8A8F98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _segment(record):
    prep, seg = full_options()
    with contextlib.redirect_stdout(io.StringIO()):
        rec, proc = prepare_record("data/mitdb", record, "MLII", **prep)
        return segment_record(rec, proc, **seg)


def figure_onde_p(records=("209", "209", "208")):
    cache = {r: _segment(r) for r in set(records)}
    feats = {r: extract_clinical_features(cache[r]) for r in cache}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, cls, col, title, record in zip(ax, ["N", "S", "V"], [GREEN, "#D08A1E", RED],
                                          ["Normal (N)", "Supraventriculaire (S)", "Ventriculaire (V)"], records):
        s, f = cache[record], feats[record]
        t = np.asarray(s.time) * 1000
        beats = np.asarray(s.beats_mv)
        idx = np.where(np.asarray(s.aami) == cls)[0][:40]
        title = f"{title}, enr. {record}"
        for i in idx:
            a.plot(t, beats[i] - np.median(beats[i][(t >= BASELINE_WINDOW[0]*1000) & (t <= BASELINE_WINDOW[1]*1000)]),
                   color=col, alpha=.18, lw=.8)
        a.axvspan(P_WINDOW[0]*1000, P_WINDOW[1]*1000, color="#F2D9A6", alpha=.45, lw=0)
        a.axvspan(QRS_WINDOW[0]*1000, QRS_WINDOW[1]*1000, color="#D6DCEA", alpha=.5, lw=0)
        a.axvline(0, color=GREY, lw=.8, ls=":")
        sub = f.iloc[idx]
        a.set_title(f"{title}\nPR médian {sub.pr_ms.median():.0f} ms · corr. P {sub.p_template_corr.median():.2f}"
                    f" · corr. QRS {sub.qrs_template_corr.median():.2f}", fontsize=9.5)
        a.set_xlabel("temps relatif au pic R (ms)")
        a.text(np.mean(P_WINDOW)*1000, a.get_ylim()[1]*0.92 if a.get_ylim()[1] > 0 else 1, "fenêtre P",
               ha="center", fontsize=8.5, color="#8A6420")
    ax[0].set_ylabel("amplitude (mV)")
    fig.suptitle("Onde P, intervalle PR et ressemblance au gabarit du patient (40 battements par classe)",
                 fontsize=11, color=NAVY)
    fig.tight_layout()
    fig.savefig(OUT / "onde_p_pr.png", dpi=160)
    plt.close(fig)


def figure_importance():
    """Distribution des 7 variables cliniques par classe sur DS1 (pics annotés)."""
    from src.unified import load_split
    from src.feature_sets import CLINICAL7
    ds1 = load_split("DS1", with_literature=True)
    ds1 = ds1[ds1.aami.isin(["N", "S", "V", "F"])]
    names = {"p_amp_mv": "amplitude P (mV)", "p_area_mv_s": "aire P (mV·s)", "pr_ms": "intervalle PR (ms)",
             "p_template_corr": "corr. P / gabarit", "qrs_template_corr": "corr. QRS / gabarit",
             "t_amp_mv": "amplitude T (mV)", "t_latency_ms": "délai R→T (ms)"}
    fig, ax = plt.subplots(1, 7, figsize=(15, 3.2))
    for a, c in zip(ax, CLINICAL7):
        data = [ds1.loc[ds1.aami == k, c].clip(*ds1[c].quantile([.01, .99])) for k in "NSVF"]
        b = a.boxplot(data, tick_labels=list("NSVF"), showfliers=False, patch_artist=True, widths=.6)
        for patch, col in zip(b["boxes"], [GREEN, "#D08A1E", RED, "#7A4EA0"]):
            patch.set_facecolor(col); patch.set_alpha(.55)
        a.set_title(names[c], fontsize=9)
    fig.suptitle("Les 7 variables cliniques par classe AAMI (DS1, 50 994 battements)", fontsize=11, color=NAVY)
    fig.tight_layout()
    fig.savefig(OUT / "variables_cliniques_classes.png", dpi=160)
    plt.close(fig)


def figure_verdict(src="outputs/verdict_clin44", thr=None):
    import json
    thr = thr or json.loads((Path(src) / "seuil.json").read_text())["alert_per_hour"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, name, title in zip(ax, ["DS1_hors_pli_par_enregistrement.csv", "DS2_par_enregistrement.csv"],
                              ["DS1 : prédictions hors pli (choix du seuil)", "DS2 : test unique"]):
        d = pd.read_csv(Path(src) / name, dtype={"record": str})
        x, y = d.abnormal_expert_per_hour + 1, d.abnormal_pred_per_hour + 1
        ok = d.reference == d.ecg_abnormal_pred
        a.scatter(x[ok], y[ok], s=46, color=NAVY, label="verdict correct", zorder=3)
        a.scatter(x[~ok], y[~ok], s=70, color=RED, marker="X", label="verdict faux", zorder=3)
        for xi, yi, r in zip(x, y, d.record):
            a.annotate(r, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=GREY)
        a.axvline(31, color=GREEN, ls="--", lw=1.1)
        a.axhline(thr + 1, color=RED, ls="--", lw=1.1)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("battements anormaux ANNOTÉS par heure (+1)")
        a.set_ylabel("battements anormaux PRÉDITS par heure (+1)")
        a.set_title(title, fontsize=10)
        a.text(33, 1.3, "réf. ≥ 30/h", color=GREEN, fontsize=8)
        a.text(1.2, thr * 1.15, f"alerte ≥ {thr:.0f}/h", color=RED, fontsize=8)
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Verdict par ECG : un point = un enregistrement de 30 minutes", fontsize=11, color=NAVY)
    fig.tight_layout()
    fig.savefig(OUT / "verdict_par_ecg.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_onde_p()
    figure_importance()
    figure_verdict()
    print("figures :", sorted(p.name for p in OUT.glob("*.png")))
