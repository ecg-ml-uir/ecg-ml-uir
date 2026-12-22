"""Représentation commune des ECG détectés ou annotés, indépendante des labels."""
import numpy as np
import pandas as pd
from src.preprocessing import preprocess_ecg
from src.segmentation import SegmentedBeats, align_r_peaks, compute_rr_intervals, extract_windows
from src.rpeak import detect_r_peaks
from src.features import extract_all_features
from src.literature_features import extract_literature_features
from src.pipeline import full_options


def detected_features(signal, fs, detector, preprocessing=None, segmentation=None, with_literature=False):
    """Signal déjà sélectionné (échantillons x dérivations), sans annotations.

    sample = repère du détecteur ; r_peak = repère recalé pour l'extraction.
    Retourne le DataFrame et toutes les détections, y compris les bords non classables.
    """
    prep, seg = full_options(preprocessing, segmentation)
    processed = preprocess_ecg(signal, fs, **prep)
    ref = processed.filtered if processed.filtered.ndim == 1 else processed.filtered[:, 0]
    peaks = detect_r_peaks(ref, fs, detector)
    r = align_r_peaks(ref, peaks, fs, seg['search_seconds']) if seg['align'] else peaks
    rr = compute_rr_intervals(r, fs, seg['local_window'])
    windows, valid, time = extract_windows(processed.normalized, r, fs, seg['pre'], seg['post'])
    mv, _, _ = extract_windows(processed.filtered, r, fs, seg['pre'], seg['post'])
    meta = pd.DataFrame({'sample': peaks[valid], 'r_peak': r[valid]})
    if not valid.any():
        return meta, peaks
    n = int(valid.sum())
    segbeats = SegmentedBeats(windows, mv, peaks[valid], r[valid], np.full(n, 'X'),
                              np.full(n, 'X'), np.zeros(n, dtype=int),
                              {k: v[valid] for k, v in rr.items()}, time, len(peaks), 0, int((~valid).sum()))
    feats = extract_all_features(segbeats)
    if with_literature:
        feats = pd.concat([feats, extract_literature_features(segbeats)], axis=1)
    return pd.concat([meta, feats.reset_index(drop=True)], axis=1), peaks


def annotate_detected(df, reference_samples, reference_symbols, fs, bbb_abnormal=False):
    """Jointure aux annotations APRES l'extraction ; aucun label dans les caractéristiques."""
    from src.data_loader import BEAT_SYMBOLS, aami_class, binary_label
    from src.rpeak import match_peaks
    samples, symbols = np.asarray(reference_samples), np.asarray(reference_symbols)
    keep = np.isin(symbols, list(BEAT_SYMBOLS))
    samples, symbols = samples[keep], symbols[keep]
    mr, md = match_peaks(df['sample'].to_numpy(), samples, fs)
    sym = np.full(len(df), 'X', dtype=object)
    pos = np.full(len(df), -1, dtype=int)
    sym[md], pos[md] = symbols[mr], samples[mr]
    labels = [binary_label(s, bbb_abnormal) for s in sym]
    out = df.copy()
    out['ann_sample'] = pos
    out['symbol'] = sym
    out['aami'] = [aami_class(s) or 'X' for s in sym]
    out['label'] = [x if x is not None else -1 for x in labels]
    return out
