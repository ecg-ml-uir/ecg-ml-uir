"""Toutes les figures du rapport final et de la présentation finale, régénérées depuis le code du projet.

    python figures_presentation.py            # -> outputs/figures/

Figures produites (vraies données MIT-BIH, aucune courbe dessinée à la main) :
- pipeline.png            schéma du pipeline unique (dessiné par le code, à partir des étapes réelles)
- temps_frequence.png     un battement N et un V du patient 208 : signal, spectre de Welch, ondelettes (CWT)
- classification_233.png  10 s du patient 233 (DS2) : classe du cardiologue / décision du modèle
- classification_232.png  12 s du patient 232 (DS2) : la limite des battements S
- verdict_ecg_212_213.png deux vrais ECG de DS2 et le verdict du modèle final, sans annotation
Les autres figures viennent de : prototype1/ (étapes 3-4), revision.py, run_prototype3.py,
clinique_verdict_figures.py (voir README).
"""
import contextlib
import io
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pywt
from scipy.signal import welch

from src.preprocessing import prepare_record

OUT = Path("outputs/figures")
DATA = "data/mitdb"
NAVY, RED, GREEN, GREY = "#14213D", "#C8374B", "#3B8B5A", "#8A8F98"
MODEL = Path("outputs/models/xgb_ds1_clin44.joblib")


def _record(record):
    with contextlib.redirect_stdout(io.StringIO()):
        return prepare_record(DATA, record, "MLII")


# ------------------------------------------------------------------ pipeline
def figure_pipeline():
    steps = [("ENTRÉE", "Signal ECG\nMLII, 360 Hz", "white"),
             ("POINT 1 · P1", "Prétraitement\ndérive, filtre, z-score", "white"),
             ("POINT 4 · P3", "Pics R\nannotés ou détectés", "#FBE9EC"),
             ("POINT 2 · P1", "Variables\n37 + 7 cliniques", "white"),
             ("POINT 3 · P2", "Réduction\nPCA (option)", "#EEF1F6"),
             ("POINT 5", "Classifieurs\nLR, SVM, RF, KNN,\nXGBoost, ensembles", "white"),
             ("POINT 6", "Évaluation\nCV par patient,\nDS2, INCART", "white"),
             ("SORTIE", "Normal / anormal\npar battement\n+ verdict de l'ECG", "#14213D")]
    fig, ax = plt.subplots(figsize=(16, 3.4))
    ax.set_xlim(0, 16.4); ax.set_ylim(0, 3.4); ax.axis("off")
    w, gap = 1.75, 0.27
    for i, (tag, text, color) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        dashed = color == "#EEF1F6"
        ax.add_patch(FancyBboxPatch((x, 0.75), w, 1.75, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=color, ec=RED if color == "#FBE9EC" else NAVY, lw=1.6,
                                    ls="--" if dashed else "-"))
        tc = "white" if color == NAVY else NAVY
        ax.text(x + w / 2, 2.22, tag, ha="center", va="center", fontsize=7.5, color=RED, fontweight="bold")
        ax.text(x + w / 2, 1.5, text, ha="center", va="center", fontsize=9, color=tc)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 1.62), xytext=(x + w + 0.02, 1.62),
                        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4))
    ax.text(8, 0.3, "Un seul programme : python main.py  ·  --dim-red pca (prototype 2)  ·  "
            "--peaks nk_neurokit --labels dbscan (prototype 3)", ha="center", fontsize=9, color=GREY)
    fig.savefig(OUT / "pipeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ temps / fréquence
def figure_temps_frequence():
    rec, p = _record("208")
    fs, x = rec["fs"], p.filtered
    ann, sym = rec["ann_samples"], rec["ann_symbols"]

    def first(s, after=100000):
        return ann[np.flatnonzero((sym == s) & (ann > after))[0]]

    fig, axes = plt.subplots(3, 2, figsize=(11, 8))
    for col, (s, title, color) in enumerate([("N", "Battement normal (N)", NAVY),
                                             ("V", "Extrasystole ventriculaire (V)", RED)]):
        r = first(s)
        seg = x[r - 90: r + 162]
        t = (np.arange(len(seg)) - 90) / fs
        axes[0, col].plot(t * 1000, seg, color=color)
        axes[0, col].set_title(title + " : domaine temporel", fontsize=10)
        axes[0, col].set_xlabel("temps autour du pic R (ms)"); axes[0, col].set_ylabel("mV")
        f, pxx = welch(seg, fs=fs, nperseg=128)
        axes[1, col].semilogy(f, pxx, color=color); axes[1, col].set_xlim(0, 60)
        axes[1, col].set_ylim(1e-7, pxx.max() * 3)
        axes[1, col].set_title("Spectre de Welch : quelles fréquences ?", fontsize=10)
        axes[1, col].set_xlabel("fréquence (Hz)")
        freqs = np.array([3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 20, 24, 28, 32, 36, 40])
        scales = pywt.central_frequency("morl") * fs / freqs
        coef, _ = pywt.cwt(seg, scales, "morl", sampling_period=1 / fs)
        axes[2, col].imshow(np.abs(coef) ** 2, aspect="auto", cmap="magma", origin="lower",
                            extent=[t[0] * 1000, t[-1] * 1000, 0, len(freqs)])
        axes[2, col].set_yticks(np.arange(len(freqs))[::3] + 0.5, freqs[::3])
        axes[2, col].set_title("Ondelettes (CWT) : quelles fréquences et quand ?", fontsize=10)
        axes[2, col].set_xlabel("temps (ms)"); axes[2, col].set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(OUT / "temps_frequence.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ signal classé (prototype 1)
def _ds2_predictions():
    """XGBoost, 37 variables, pics annotés, appris sur DS1 (configuration du prototype 1)."""
    from src.feature_sets import columns_for
    from src.unified import fit_model, load_split, predict_model
    from src.data_loader import patient_id
    ds1, ds2 = load_split("DS1"), load_split("DS2")
    cols = columns_for(ds1, "all37")
    keep = ds1.label.to_numpy() >= 0
    groups = ds1.record.astype(str).map(patient_id).to_numpy()
    clf = fit_model("xgb", ds1[cols].to_numpy(float)[keep], ds1.label.to_numpy()[keep], groups[keep])
    pred, _ = predict_model(clf, ds2[cols].to_numpy(float))
    return ds2.assign(pred=pred, record=ds2.record.astype(str))


def _strip(ds2, record, start_s, dur_s, fname, title):
    rec, p = _record(record)
    fs, x = rec["fs"], p.filtered
    a, b = int(start_s * fs), int((start_s + dur_s) * fs)
    d = ds2[(ds2.record == record) & (ds2.r_peak >= a) & (ds2.r_peak < b)]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(np.arange(a, b) / fs, x[a:b], color=NAVY, lw=0.9)
    top, low = x[a:b].max(), x[a:b].min()
    for _, r in d.iterrows():
        tt = r.r_peak / fs
        ok = r.pred == r.label
        ax.axvspan(tt - 0.2, tt + 0.35, color=RED if r.pred == 1 else GREEN, alpha=0.13 if ok else 0.30, lw=0)
        ax.text(tt, top * 1.18, r.aami, ha="center", fontsize=9, color=NAVY, fontweight="bold")
        ax.text(tt, top * 1.05, "anormal" if r.pred == 1 else "normal", ha="center", fontsize=7,
                color=RED if r.pred == 1 else GREEN)
        if not ok:
            ax.text(tt, low * 1.25, "erreur", ha="center", fontsize=7)
    ax.set_ylim(low * 1.45, top * 1.32)
    ax.set_xlabel("temps (s)"); ax.set_ylabel("mV"); ax.set_title(title, fontsize=10, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def _window(ds2, record, cls, dur=10, fs=360.0):
    d = ds2[ds2.record == record]
    best, bt = -1, 0
    for t0 in np.arange(0, 1790, 5):
        w = d[(d.r_peak >= t0 * fs) & (d.r_peak < (t0 + dur) * fs)]
        n = (w.aami == cls).sum()
        if 2 <= n <= 5 and (w.pred == w.label).mean() >= 0.9 and n > best:
            best, bt = n, t0
    return bt


def figures_signal_classe():
    ds2 = _ds2_predictions()
    _strip(ds2, "233", _window(ds2, "233", "V"), 10, "classification_233.png",
           "Enregistrement 233 (patient jamais vu) : en haut la classe donnée par le cardiologue, "
           "en dessous la décision du modèle (XGBoost, 37 variables)")
    _strip(ds2, "232", 600, 12, "classification_232.png",
           "Enregistrement 232 : les battements S, au rythme lent du patient, sont plus difficiles")


# ------------------------------------------------------------------ verdict sur deux vrais ECG
def figure_verdict_ecg(records=("212", "213"), start_s=60, dur_s=8):
    """Modèle final (44 variables, pics détectés), appliqué au signal seul : aucune annotation lue."""
    if not MODEL.exists():
        subprocess.run([sys.executable, "main.py", "--peaks", "nk_neurokit", "--model", "xgb", "--cv", "0",
                        "--save-model", str(MODEL)], check=True)
    from src.inference import load_artifact, predict_record
    art = load_artifact(MODEL)
    fig, axes = plt.subplots(len(records), 1, figsize=(14, 2.9 * len(records)))
    for ax, r in zip(np.atleast_1d(axes), records):
        pred, v = predict_record(art, f"{DATA}/{r}", with_verdict=True)
        rec, p = _record(r)
        fs, x = rec["fs"], p.filtered
        t0 = start_s
        if v["level"] == 2:   # ECG anormal : la fenêtre qui montre le plus de battements jugés anormaux
            ab_t = pred.loc[pred.prediction == 1, "r_peak"].to_numpy() / fs
            starts = np.arange(5, len(x) / fs - dur_s - 5, 1.0)
            t0 = float(starts[np.argmax([((ab_t >= s0) & (ab_t < s0 + dur_s)).sum() for s0 in starts])])
        a, b = int(t0 * fs), int((t0 + dur_s) * fs)
        ax.plot(np.arange(a, b) / fs, x[a:b], color=NAVY, lw=0.9)
        top = x[a:b].max()
        for _, row in pred[(pred.r_peak >= a) & (pred.r_peak < b)].iterrows():
            tt = row.r_peak / fs
            ab = row.prediction == 1
            ax.axvspan(tt - 0.2, tt + 0.35, color=RED if ab else GREEN, alpha=0.18, lw=0)
            ax.text(tt, top * 1.08, "anormal" if ab else "normal", ha="center", fontsize=7.5,
                    color=RED if ab else GREEN)
        ax.set_ylim(x[a:b].min() * 1.3, top * 1.3)
        col = RED if v["level"] == 2 else GREEN
        ax.set_title(f"ECG {r} · {v['duration_min']:.0f} min · {v['beats']} battements · "
                     f"{v['abnormal_beats']} anormaux ({v['abnormal_per_hour']:.0f} par heure)   →   {v['verdict']}",
                     fontsize=10.5, loc="left", color=col, fontweight="bold")
        ax.set_ylabel("mV")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[-1].set_xlabel("temps (s) · 8 secondes montrées sur 30 minutes analysées")
    fig.tight_layout()
    fig.savefig(OUT / "verdict_ecg_212_213.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_pipeline(); print("pipeline.png")
    figure_temps_frequence(); print("temps_frequence.png")
    figures_signal_classe(); print("classification_233.png, classification_232.png")
    figure_verdict_ecg(); print("verdict_ecg_212_213.png")
    print("figures dans", OUT)
