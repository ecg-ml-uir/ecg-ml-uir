"""Prototype 3 - étape 11 : détection automatique des pics R (sans annotations).

Deux détecteurs :
- pan_tompkins : implémentation du groupe, d'après Pan & Tompkins (1985), IEEE TBME 32(3) ;
- neurokit : détecteurs de la bibliothèque NeuroKit2 (nk.ecg_peaks), plusieurs méthodes.

Évaluation (norme ANSI/AAMI EC57) : appariement un-pour-un des pics détectés avec les
annotations de battements, tolérance fixée AVANT les tests à 150 ms ; sensibilité Se = TP/(TP+FN),
valeur prédictive positive +P = TP/(TP+FP), erreur temporelle des pics appariés.
Les annotations ne servent QU'À l'évaluation, jamais à la détection.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

MATCH_TOLERANCE_S = 0.150   # EC57 : fenêtre d'appariement de 150 ms


# --------------------------------------------------------------------------------------
# Pan-Tompkins
# --------------------------------------------------------------------------------------
def pan_tompkins_signals(signal, fs):
    """Étapes intermédiaires : passe-bande 5-15 Hz, dérivée, carré, intégration 150 ms."""
    x = np.asarray(signal, dtype=float)
    sos = butter(2, (5.0, 15.0), btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, x)                      # aller-retour : pas de délai de phase
    derivative = np.gradient(filtered) * fs             # mV/s, accentue les fortes pentes
    squared = derivative ** 2                           # positif, amplifie les pentes du QRS
    width = max(1, round(0.150 * fs))                   # 150 ms ~ durée d'un QRS large
    integrated = np.convolve(squared, np.ones(width) / width, mode="same")
    return filtered, derivative, squared, integrated


def _local_maxima(x, min_distance):
    """Maxima locaux séparés d'au moins min_distance échantillons (le plus haut gagne)."""
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(x, distance=min_distance)
    return peaks


def pan_tompkins(signal, fs, refractory_s=0.200, searchback_factor=1.66, t_wave_window_s=0.360):
    """Détecte les pics R ; renvoie les indices (échantillons) dans le signal d'entrée.

    Seuils adaptatifs sur le signal intégré : SPKI/NPKI (niveaux signal/bruit),
    seuil = NPKI + 0,25 (SPKI - NPKI). Période réfractaire de 200 ms, recherche des
    battements manqués quand un RR dépasse 1,66 x la moyenne des 8 derniers RR (seuil divisé
    par 2), rejet des ondes T (pente < 1/2 de la pente du QRS précédent dans les 360 ms).
    Le pic R est ensuite localisé sur le signal filtré (maximum de |x| à ±75 ms).
    """
    x = np.asarray(signal, dtype=float)
    filtered, derivative, _, integrated = pan_tompkins_signals(x, fs)
    refractory = round(refractory_s * fs)
    candidates = _local_maxima(integrated, refractory)
    if len(candidates) == 0:
        return np.array([], dtype=int)

    # initialisation sur les 2 premières secondes
    init = integrated[: int(2 * fs)]
    spki = 0.25 * init.max()
    npki = 0.5 * np.mean(init)
    threshold = npki + 0.25 * (spki - npki)

    qrs, rr_hist, slopes = [], [], []
    half_window = round(0.075 * fs)

    def slope_at(i):
        lo, hi = max(0, i - half_window), min(len(derivative), i + half_window)
        return np.max(np.abs(derivative[lo:hi]))

    i = 0
    while i < len(candidates):
        c = candidates[i]
        value = integrated[c]
        accepted = False
        if value > threshold:
            if qrs and c - qrs[-1] < round(t_wave_window_s * fs) and slopes:
                is_t_wave = slope_at(c) < 0.5 * slopes[-1]
            else:
                is_t_wave = False
            if not is_t_wave:
                accepted = True
        if accepted:
            if qrs:
                rr_hist.append(c - qrs[-1])
            qrs.append(c)
            slopes.append(slope_at(c))
            spki = 0.125 * value + 0.875 * spki
        else:
            npki = 0.125 * value + 0.875 * npki
        threshold = npki + 0.25 * (spki - npki)

        # recherche arrière : intervalle trop long sans QRS -> seuil réduit de moitié
        if len(rr_hist) >= 2 and i + 1 < len(candidates):
            rr_mean = np.mean(rr_hist[-8:])
            nxt = candidates[i + 1]
            if nxt - qrs[-1] > searchback_factor * rr_mean:
                between = candidates[(candidates > qrs[-1] + refractory) & (candidates < nxt)]
                if len(between):
                    best = between[np.argmax(integrated[between])]
                    if integrated[best] > 0.5 * threshold:
                        rr_hist.append(best - qrs[-1])
                        qrs.append(best)
                        slopes.append(slope_at(best))
                        spki = 0.25 * integrated[best] + 0.75 * spki
                        threshold = npki + 0.25 * (spki - npki)
        i += 1

    # localisation du sommet R sur le signal d'entrée filtré (QRS positif ou négatif)
    peaks = []
    for q in qrs:
        lo, hi = max(0, q - half_window), min(len(x), q + half_window + 1)
        peaks.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    peaks = np.unique(np.asarray(peaks, dtype=int))
    # deux détections sur le même complexe : garder la plus haute
    keep = [peaks[0]] if len(peaks) else []
    for p in peaks[1:]:
        if p - keep[-1] < refractory:
            if abs(x[p]) > abs(x[keep[-1]]):
                keep[-1] = p
        else:
            keep.append(p)
    return np.asarray(keep, dtype=int)


# --------------------------------------------------------------------------------------
# NeuroKit2
# --------------------------------------------------------------------------------------
NEUROKIT_METHODS = ["neurokit", "pantompkins1985", "hamilton2002", "elgendi2010"]


def neurokit_peaks(signal, fs, method="neurokit"):
    """Pics R par NeuroKit2 (nk.ecg_peaks), signal déjà prétraité en entrée."""
    import neurokit2 as nk
    _, info = nk.ecg_peaks(np.asarray(signal, dtype=float), sampling_rate=int(fs), method=method,
                           correct_artifacts=False)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def detect_r_peaks(signal, fs, method="pan_tompkins"):
    """Point d'entrée unique : 'pan_tompkins' (groupe) ou une méthode NeuroKit2."""
    if method == "pan_tompkins":
        return pan_tompkins(signal, fs)
    if method.startswith("nk_"):
        method = method[3:]
    if method in NEUROKIT_METHODS:
        return neurokit_peaks(signal, fs, method)
    raise ValueError(f"Détecteur inconnu : {method}")


# --------------------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------------------
def match_peaks(detected, reference, fs, tolerance_s=MATCH_TOLERANCE_S):
    """Appariement un-pour-un, glouton par distance croissante, à ±tolérance.

    Renvoie (indices_ref_appariés, indices_det_appariés) de même longueur.
    """
    det = np.asarray(detected, dtype=int)
    ref = np.asarray(reference, dtype=int)
    tol = round(tolerance_s * fs)
    if len(det) == 0 or len(ref) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    # paires candidates : pour chaque référence, détections dans la fenêtre
    pairs = []
    j0 = 0
    for i, r in enumerate(ref):
        while j0 < len(det) and det[j0] < r - tol:
            j0 += 1
        j = j0
        while j < len(det) and det[j] <= r + tol:
            pairs.append((abs(int(det[j]) - int(r)), i, j))
            j += 1
    pairs.sort()
    used_r, used_d, mr, md = set(), set(), [], []
    for _, i, j in pairs:
        if i not in used_r and j not in used_d:
            used_r.add(i)
            used_d.add(j)
            mr.append(i)
            md.append(j)
    order = np.argsort(mr)
    return np.asarray(mr, dtype=int)[order], np.asarray(md, dtype=int)[order]


def detection_metrics(detected, reference, fs, tolerance_s=MATCH_TOLERANCE_S):
    """Se, +P, F1 de détection et erreur temporelle (ms) des pics appariés."""
    mr, md = match_peaks(detected, reference, fs, tolerance_s)
    tp = len(mr)
    fn = len(reference) - tp
    fp = len(detected) - tp
    err = (np.asarray(detected)[md] - np.asarray(reference)[mr]) / fs * 1000 if tp else np.array([])
    se = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    return dict(tp=tp, fn=fn, fp=fp, se=se, ppv=ppv,
                f1_detection=2 * se * ppv / (se + ppv) if se + ppv else np.nan,
                err_mean_ms=float(np.mean(err)) if tp else np.nan,
                err_abs_median_ms=float(np.median(np.abs(err))) if tp else np.nan)
