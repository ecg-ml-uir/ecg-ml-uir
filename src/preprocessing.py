"""Prétraitement ECG hors ligne, par enregistrement et par dérivation."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, welch


@dataclass(frozen=True)
class PreprocessedECG:
    """États intermédiaires du signal ; même forme que l'entrée."""
    raw: np.ndarray
    baseline: np.ndarray
    corrected: np.ndarray
    filtered: np.ndarray
    normalized: np.ndarray


def _signal(signal, fs):
    x = np.asarray(signal, dtype=float)
    if x.ndim not in (1, 2) or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('Signal non vide et fini attendu (échantillons[, dérivations]).')
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('fs doit être strictement positive.')
    return x


def _odd_samples(seconds, fs):
    n = max(1, round(seconds * fs))
    return n if n % 2 else n + 1


def _zero_phase(x, fs, cutoff, kind, order):
    sos = butter(order, cutoff, btype=kind, fs=fs, output='sos')
    # Ne pas réduire silencieusement le padding pour un ECG trop court.
    return sosfiltfilt(sos, x, axis=0)


def remove_baseline(signal, fs, method='median'):
    """Retourne (signal corrigé, ligne de base estimée), en mV.

    median : médianes successives de 200 et 600 ms ; highpass : 0,5 Hz.
    none permet une expérience sans correction dédiée.
    """
    x = _signal(signal, fs)
    if method == 'median':
        def med(a, seconds):
            n = _odd_samples(seconds, fs)
            return median_filter(a, size=n if a.ndim == 1 else (n, 1), mode='reflect')
        base = med(med(x, .2), .6)
        return x - base, base
    if method == 'highpass':
        corrected = _zero_phase(x, fs, .5, 'highpass', 4)
        return corrected, x - corrected
    if method == 'none':
        return x.copy(), np.zeros_like(x)
    raise ValueError(f'Méthode de ligne de base inconnue : {method}')


def filter_ecg(signal, fs, low=.5, high=40., order=4, method='bandpass'):
    """Butterworth en sections du second ordre, aller-retour, axe temporel.

    lowpass permet d'isoler l'effet du retrait de base déjà appliqué.
    none permet d'étudier l'absence de ce filtre.
    """
    x = _signal(signal, fs)
    if method == 'none':
        return x.copy()
    if order < 1 or not 0 < high < fs / 2:
        raise ValueError('Il faut un ordre positif et 0 < high < fs/2.')
    if method == 'lowpass':
        return _zero_phase(x, fs, high, 'lowpass', order)
    if method != 'bandpass' or not 0 < low < high:
        raise ValueError('Filtre inconnu ou fréquences de coupure invalides.')
    return _zero_phase(x, fs, (low, high), 'bandpass', order)


def normalize_ecg(signal, method='zscore'):
    """Normalise chaque dérivation sur l'enregistrement, pas sur le dataset.

    Une dérivation constante devient nulle. Aucune statistique inter-patients.
    """
    x = _signal(signal, 1.)
    if method == 'none':
        return x.copy()
    if method == 'zscore':
        center, scale = x.mean(axis=0), x.std(axis=0)
    elif method == 'minmax':
        center, scale = x.min(axis=0), np.ptp(x, axis=0)
    else:
        raise ValueError(f'Normalisation inconnue : {method}')
    return np.divide(x - center, scale, out=np.zeros_like(x), where=scale > 0)


def preprocess_ecg(signal, fs, baseline='median', filter_method='bandpass',
                   norm='zscore', low=.5, high=40., order=4):
    """Pipeline configurable ; conserve le signal filtré en mV pour la morphologie."""
    raw = _signal(signal, fs)
    corrected, base = remove_baseline(raw, fs, baseline)
    filtered = filter_ecg(corrected, fs, low, high, order, filter_method)
    normalized = normalize_ecg(filtered, norm)
    return PreprocessedECG(raw, base, corrected, filtered, normalized)


def power_spectrum(signal, fs, window_seconds=4.):
    """Densité spectrale de puissance Welch, en mV²/Hz si entrée en mV."""
    x = _signal(signal, fs)
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError('Durée Welch invalide.')
    return welch(x, fs=fs, nperseg=min(len(x), max(1, round(window_seconds * fs))), axis=0)


def prepare_record(data_dir, record, lead='MLII', **kwargs):
    """Charge avec l'étape 2 et prétraite les dérivations choisies."""
    from src.data_loader import lead_indices, load_record

    rec = load_record(data_dir, record)
    idx = lead_indices(rec['sig_names'], lead)
    if idx is None:
        raise ValueError(f'{record} : MLII absente ; vérifier les enregistrements exclus.')
    rec['selected_leads'] = [rec['sig_names'][i] for i in idx]
    x = rec['signals'][:, idx]
    if len(idx) == 1:
        x = x[:, 0]
    return rec, preprocess_ecg(x, rec['fs'], **kwargs)

