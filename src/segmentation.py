"""Recalage QRS, fenêtres fixes et intervalles RR, pour ECG annotés."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentedBeats:
    """Lignes synchronisées ; beats en (battements, échantillons[, dérivations])."""
    beats: np.ndarray
    beats_mv: np.ndarray
    samples: np.ndarray          # annotation d'origine
    r_peaks: np.ndarray          # sommet QRS recalé
    symbols: np.ndarray
    aami: np.ndarray
    labels: np.ndarray
    rr: dict
    time: np.ndarray
    total_beats: int            # annotations de battement, Q comprises
    excluded_q: int
    excluded_edges: int         # fenêtres incomplètes hors Q


def _peaks(peaks):
    p = np.asarray(peaks)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p != np.floor(p)):
        raise ValueError('Positions entières attendues.')
    p = p.astype(np.int64)
    if np.any(p < 0) or np.any(np.diff(p) <= 0):
        raise ValueError('Positions positives ou nulles, strictement croissantes attendues.')
    return p


def align_r_peaks(signal, peaks, fs, search_seconds=.05):
    """Maximum de |ECG filtré| à ±50 ms (QRS positif ou négatif).

    Les recherches sont bornées par les milieux entre annotations voisines,
    pour éviter que deux annotations soient attirées par le même complexe.
    En cas d'égalité, le maximum le plus proche de l'annotation est choisi.
    """
    x = np.asarray(signal, dtype=float)
    p = _peaks(peaks)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Une dérivation finie est requise pour le recalage.')
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(search_seconds) or search_seconds < 0:
        raise ValueError('Fréquence ou durée de recherche invalide.')
    if np.any(p >= len(x)):
        raise ValueError('Annotation en dehors du signal.')
    radius = round(search_seconds * fs)
    out = p.copy()
    mid = (p[:-1] + p[1:]) // 2
    for i, sample in enumerate(p):
        lo = max(0, sample - radius, mid[i-1] + 1 if i else 0)
        hi = min(len(x)-1, sample + radius, mid[i] if i < len(mid) else len(x)-1)
        values = np.abs(x[lo:hi+1])
        candidates = lo + np.flatnonzero(values == values.max())
        out[i] = candidates[np.argmin(np.abs(candidates - sample))]
    return out


def compute_rr_intervals(peaks, fs, local_window=10):
    """RR en secondes, sur la chronologie complète des battements.

    rr_local = moyenne des 10 derniers RR disponibles, dont rr_prev ;
    rr_mean = moyenne sur tout l'enregistrement (analyse hors ligne).
    RR manquants et ratios indéfinis restent NaN pour l'imputation future.
    """
    p = _peaks(peaks)
    if not np.isfinite(fs) or fs <= 0 or not isinstance(local_window, (int, np.integer)) or local_window < 1:
        raise ValueError('fs et local_window doivent être positifs.')
    n = len(p)
    intervals = np.diff(p) / fs
    prev, nxt, local = (np.full(n, np.nan) for _ in range(3))
    if n > 1:
        prev[1:], nxt[:-1] = intervals, intervals
        cumulative = np.r_[0., np.cumsum(intervals)]
        end = np.arange(1, n)
        start = np.maximum(0, end - local_window)
        local[1:] = (cumulative[end] - cumulative[start]) / (end - start)
    mean = np.full(n, intervals.mean() if len(intervals) else np.nan)
    def ratio(a, b):
        return np.divide(a, b, out=np.full(n, np.nan), where=np.isfinite(b) & (b > 0))
    return dict(rr_prev=prev, rr_next=nxt, rr_local=local, rr_mean=mean,
                rr_prev_next_ratio=ratio(prev, nxt), rr_prev_local_ratio=ratio(prev, local),
                rr_next_local_ratio=ratio(nxt, local), rr_prev_mean_ratio=ratio(prev, mean))


def extract_windows(signal, peaks, fs, pre=.25, post=.45):
    """Fenêtres [R-pre, R+post), sans padding ; retourne fenêtres, masque, temps."""
    x, p = np.asarray(signal), _peaks(peaks)
    if x.ndim not in (1, 2) or not np.isfinite(fs) or fs <= 0 or not np.isfinite([pre, post]).all() or pre < 0 or post <= 0:
        raise ValueError('Signal, fréquence ou durées de fenêtre invalides.')
    before, after = round(pre * fs), round(post * fs)
    if after < 1:
        raise ValueError('La fenêtre doit contenir au moins un échantillon après le début du pic.')
    offsets = np.arange(-before, after)
    valid = (p - before >= 0) & (p + after <= len(x))
    return x[p[valid, None] + offsets], valid, offsets / fs


def segment_beats(signal, ann_samples, ann_symbols, fs, *, alignment_signal=None,
                  filtered_signal=None, pre=.25, post=.45, search_seconds=.05,
                  local_window=10, bbb_abnormal=False, align=True):
    """Segmente les annotations AAMI N/S/V/F, en gardant Q pour le calcul RR.

    signal : signal normalisé, 1D ou 2D. alignment_signal : dérivation filtrée
    non normalisée utilisée pour le recalage (par défaut première colonne).
    filtered_signal : signal en mV, de même forme, pour les features physiques.
    """
    from src.data_loader import BEAT_SYMBOLS, aami_class, binary_label

    x = np.asarray(signal, dtype=float)
    if x.ndim not in (1, 2) or not np.isfinite(x).all() or not len(x):
        raise ValueError('Signal non vide et fini attendu.')
    samples = np.asarray(ann_samples)
    symbols = np.asarray(ann_symbols)
    if samples.ndim != 1 or symbols.shape != samples.shape:
        raise ValueError('Annotations et symboles doivent être des vecteurs de même taille.')
    is_beat = np.isin(symbols, list(BEAT_SYMBOLS))
    p, symbols = _peaks(samples[is_beat]), symbols[is_beat]
    ref = np.asarray(alignment_signal) if alignment_signal is not None else (x if x.ndim == 1 else x[:, 0])
    mv = np.asarray(filtered_signal) if filtered_signal is not None else x
    if ref.shape != (len(x),) or mv.shape != x.shape or not np.isfinite(mv).all():
        raise ValueError('Signaux de référence et filtré incompatibles.')
    if np.any(p >= len(x)):
        raise ValueError('Annotation en dehors du signal.')
    r = align_r_peaks(ref, p, fs, search_seconds) if align else p.copy()
    rr = compute_rr_intervals(r, fs, local_window)
    classes = np.asarray([aami_class(s) for s in symbols], dtype=str)
    labels = np.asarray([binary_label(s, bbb_abnormal) for s in symbols], dtype=object)
    eligible = np.asarray([label is not None for label in labels], dtype=bool)
    windows, valid, time = extract_windows(x, r, fs, pre, post)
    windows_mv, _, _ = extract_windows(mv, r, fs, pre, post)
    keep = eligible & valid
    return SegmentedBeats(windows[eligible[valid]], windows_mv[eligible[valid]], p[keep], r[keep],
                          symbols[keep], classes[keep], labels[keep].astype(int),
                          {k: v[keep] for k, v in rr.items()}, time, len(p),
                          int((~eligible).sum()), int((eligible & ~valid).sum()))


def segment_record(rec, processed, **kwargs):
    """Interface pour les étapes 5/6 : même recalage sur toutes les dérivations."""
    filtered = processed.filtered
    ref = filtered if filtered.ndim == 1 else filtered[:, 0]  # MLII en mode both
    return segment_beats(processed.normalized, rec['ann_samples'], rec['ann_symbols'], rec['fs'],
                         alignment_signal=ref, filtered_signal=filtered, **kwargs)

