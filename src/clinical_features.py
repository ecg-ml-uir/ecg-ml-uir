"""Variables cliniques (connaissances du cardiologue) : onde P, intervalle PR, gabarits du patient.

Demande de l'encadrant (réunion du 17 novembre) : injecter dans le pipeline les connaissances du
domaine, par exemple l'onde P et l'intervalle PR. Un battement S naît dans les oreillettes : son
onde P est absente, déformée ou trop proche du QRS ; un battement V n'a pas d'onde P avant lui et
son QRS ne ressemble pas au QRS habituel du patient.

Mesures sur le battement filtré en millivolts (segmented.beats_mv, fenêtre -0,25 / +0,45 s),
temps relatif au pic R :
- p_amp_mv          amplitude signée de l'onde P (écart maximal à la ligne de base, -240 à -60 ms)
- p_area_mv_s       aire de |signal| dans la fenêtre de l'onde P (énergie auriculaire)
- pr_ms             délai sommet de P -> pic R (approximation de l'intervalle PR)
- p_template_corr   corrélation de la fenêtre P avec l'onde P médiane du même enregistrement
- qrs_template_corr corrélation du QRS (-60 à +100 ms) avec le QRS médian du même enregistrement
(l'amplitude de l'onde T et le délai R -> T, approximation du QT, sont déjà dans
src/literature_features.py : t_amp_mv, t_latency_ms)

Les gabarits sont les médianes de TOUS les battements de l'enregistrement : aucune annotation,
aucun label ; comme le RR moyen, cela suppose l'enregistrement complet (analyse hors ligne).
"""
import numpy as np
import pandas as pd

BASELINE_WINDOW = (-0.25, -0.22)   # segment TP avant l'onde P
P_WINDOW = (-0.24, -0.06)          # l'onde P précède le QRS de 120 à 200 ms environ
QRS_WINDOW = (-0.06, 0.10)

CLINICAL_COLUMNS = ["p_amp_mv", "p_area_mv_s", "pr_ms", "p_template_corr", "qrs_template_corr"]


def _beats(segmented):
    b = np.asarray(segmented.beats_mv, dtype=float)
    if b.ndim == 3:
        b = b[:, :, 0]
    if b.ndim != 2:
        raise ValueError("Dimensions des battements invalides.")
    return b


def _mask(time, window):
    m = (time >= window[0]) & (time <= window[1])
    if m.sum() < 3:
        raise ValueError(f"Fenêtre {window} trop courte pour ce découpage.")
    return m


def _row_corr(x, template):
    """Corrélation de Pearson de chaque ligne de x avec un gabarit (0 si une ligne est plate)."""
    xc = x - x.mean(axis=1, keepdims=True)
    tc = template - template.mean()
    num = xc @ tc
    den = np.sqrt((xc ** 2).sum(axis=1) * (tc ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / den, 0.0)
    return r


def extract_clinical_features(segmented):
    beats = _beats(segmented)
    time = np.asarray(segmented.time, dtype=float)
    if len(beats) == 0:
        return pd.DataFrame(columns=CLINICAL_COLUMNS)
    base = np.median(beats[:, _mask(time, BASELINE_WINDOW)], axis=1, keepdims=True)
    x = beats - base
    pm, qm = _mask(time, P_WINDOW), _mask(time, QRS_WINDOW)
    p_seg, p_time = x[:, pm], time[pm]
    idx = np.argmax(np.abs(p_seg), axis=1)
    rows = np.arange(len(p_seg))
    p_template = np.median(p_seg, axis=0)
    qrs = x[:, qm]
    qrs_template = np.median(qrs, axis=0)
    return pd.DataFrame({
        "p_amp_mv": p_seg[rows, idx],
        "p_area_mv_s": np.trapezoid(np.abs(p_seg), x=p_time, axis=1),
        "pr_ms": -p_time[idx] * 1000.0,
        "p_template_corr": _row_corr(p_seg, p_template),
        "qrs_template_corr": _row_corr(qrs, qrs_template),
    })
