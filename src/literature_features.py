"""Variables inspirées de la littérature (révision du choix des 37 features).

Références :
- de Chazal, O'Dwyer & Reilly (2004), IEEE TBME 51(7) : RR + morphologie du QRS et de l'onde T
  échantillonnées (10 points QRS, 9 points T).
- Llamedo & Martínez (2011), IEEE TBME 58(3) ; Mar et al. (2011), IEEE TBME 58(8) :
  sélection flottante -> environ 8 variables (RR + quelques mesures de forme).
- Lin & Yang (2014), Math. Probl. Eng. : RR normalisés par le rythme du patient.

Toutes les mesures sont faites sur le battement filtré en millivolts (segmented.beats_mv),
avec le temps relatif au pic R (segmented.time, en secondes).
"""

import numpy as np
import pandas as pd

from src.segmentation import SegmentedBeats

# Fenêtres (secondes, relatives au pic R)
BASELINE_WINDOW = (-0.18, -0.12)     # segment PR : niveau de référence local
QRS_SAMPLES_WINDOW = (-0.05, 0.10)   # de Chazal : 10 points sur le QRS
T_WINDOW = (0.15, 0.44)              # onde T (la fenêtre du projet s'arrête à 0,45 s)
N_QRS_SAMPLES = 10
N_T_SAMPLES = 9


def _beats_mv(segmented: SegmentedBeats) -> np.ndarray:
    beats = np.asarray(segmented.beats_mv, dtype=float)
    if beats.ndim == 3:
        beats = beats[:, :, 0]           # première dérivation (MLII)
    if beats.ndim != 2:
        raise ValueError("Dimensions des battements invalides.")
    return beats


def _mask(time, window):
    return (time >= window[0]) & (time <= window[1])


def _baseline(beats, time):
    mask = _mask(time, BASELINE_WINDOW)
    if mask.sum() < 2:
        raise ValueError("Fenêtre trop courte pour la ligne de base.")
    return np.median(beats[:, mask], axis=1, keepdims=True)


def extract_t_wave_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Onde T : amplitude signée, amplitude absolue, latence et aire (absentes des 37 features)."""
    beats = _beats_mv(segmented)
    time = np.asarray(segmented.time, dtype=float)
    x = beats - _baseline(beats, time)
    mask = _mask(time, T_WINDOW)
    if mask.sum() < 2:
        raise ValueError("Fenêtre trop courte pour l'onde T.")
    t_seg = x[:, mask]
    t_time = time[mask]
    idx = np.argmax(np.abs(t_seg), axis=1)
    rows = np.arange(len(t_seg))
    return pd.DataFrame({
        "t_amp_mv": t_seg[rows, idx],                       # signe : T positive ou inversée
        "t_abs_mv": np.abs(t_seg[rows, idx]),
        "t_latency_ms": t_time[idx] * 1000.0,               # délai pic R -> sommet de T
        "t_area_mv_s": np.trapezoid(np.abs(t_seg), x=t_time, axis=1),
    })


def _resample_window(x, time, window, n_points):
    """n_points valeurs régulièrement espacées dans la fenêtre (interpolation linéaire)."""
    targets = np.linspace(window[0], window[1], n_points)
    return np.stack([np.interp(targets, time, beat) for beat in x])


def extract_dechazal_morphology(segmented: SegmentedBeats) -> pd.DataFrame:
    """Morphologie échantillonnée façon de Chazal (2004) : 10 points QRS + 9 points T."""
    beats = _beats_mv(segmented)
    time = np.asarray(segmented.time, dtype=float)
    x = beats - _baseline(beats, time)
    qrs = _resample_window(x, time, QRS_SAMPLES_WINDOW, N_QRS_SAMPLES)
    t = _resample_window(x, time, T_WINDOW, N_T_SAMPLES)
    cols = {f"qrs_s{i + 1}": qrs[:, i] for i in range(N_QRS_SAMPLES)}
    cols.update({f"t_s{i + 1}": t[:, i] for i in range(N_T_SAMPLES)})
    return pd.DataFrame(cols)


def extract_extra_rr(segmented: SegmentedBeats) -> pd.DataFrame:
    """RR suivant normalisé par le RR moyen du patient (Lin & Yang, 2014)."""
    rr = pd.DataFrame(segmented.rr)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rr["rr_next"] / rr["rr_mean"]
    return pd.DataFrame({"rr_next_mean_ratio": ratio.to_numpy(float)})


def extract_literature_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Toutes les variables ajoutées par la révision bibliographique et les variables cliniques."""
    from src.clinical_features import extract_clinical_features
    frames = [extract_extra_rr(segmented), extract_t_wave_features(segmented),
              extract_dechazal_morphology(segmented), extract_clinical_features(segmented)]
    out = pd.concat(frames, axis=1)
    if len(out) != len(segmented.labels):
        raise ValueError("Nombre de battements incohérent.")
    return out


# --------------------------------------------------------------------------------------
# Jeux de variables candidats, fixés AVANT tout résultat (choix sur DS1 uniquement)
# --------------------------------------------------------------------------------------
RR_ABS = ["rr_prev", "rr_next", "rr_local", "rr_mean"]
RR_REL = ["rr_prev_local_ratio", "rr_next_local_ratio", "rr_prev_mean_ratio", "rr_next_mean_ratio"]
QRS5 = ["lead1_qrs_peak_abs_mv", "lead1_qrs_peak_to_peak_mv", "lead1_qrs_half_width_ms",
        "lead1_qrs_rising_slope", "lead1_qrs_falling_slope"]
DECHAZAL_MORPHO = [f"qrs_s{i}" for i in range(1, N_QRS_SAMPLES + 1)] + [f"t_s{i}" for i in range(1, N_T_SAMPLES + 1)]


def candidate_sets(reference_37):
    """Jeux candidats : nom -> (liste de colonnes, source bibliographique)."""
    return {
        "reference_37": (list(reference_37), "Prototype 1 (référence)"),
        "dechazal_24": (RR_ABS + ["lead1_qrs_half_width_ms"] + DECHAZAL_MORPHO,
                        "de Chazal et al. 2004 : RR + QRS/T échantillonnés"),
        "mar_llamedo_8": (["rr_prev", "rr_next", "rr_mean", "lead1_qrs_half_width_ms",
                           "lead1_qrs_peak_to_peak_mv", "lead1_qrs_peak_abs_mv",
                           "lead1_qrs_rising_slope", "lead1_dwt_d3_ratio"],
                          "Mar et al. 2011 / Llamedo & Martínez 2011 : ~8 variables"),
        "propose_15": (RR_ABS + RR_REL + QRS5 + ["t_amp_mv", "lead1_dwt_d3_ratio"],
                       "Synthèse : RR + RR normalisés + QRS + onde T + 1 ondelette"),
        "propose_14_sans_T": (RR_ABS + RR_REL + QRS5 + ["lead1_dwt_d3_ratio"],
                              "Ablation : apport de l'onde T"),
        "propose_11_relatif": (RR_REL + QRS5 + ["t_amp_mv", "lead1_dwt_d3_ratio"],
                               "Sans RR absolus (piège du patient 232)"),
    }
