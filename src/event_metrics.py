"""Évaluation événementielle : classification + détection, sans ignorer les pics manqués."""
import numpy as np
from src.rpeak import match_peaks
from src.data_loader import BEAT_SYMBOLS, aami_class, binary_label


def event_counts(samples, predicted, ref_samples, ref_symbols, fs, bbb_abnormal=False):
    """Événement positif = alerte sur battement anormal, appariée à ±150 ms.

    Références Q = ignorées. Toute alerte non appariée est un faux positif.
    Une anomalie manquée (détection ou classification) est un faux négatif.
    Les fenêtres de bord non classées sont des détections manquées à ce stade.
    """
    samples, predicted = np.asarray(samples), np.asarray(predicted)
    ref_samples, ref_symbols = np.asarray(ref_samples), np.asarray(ref_symbols)
    eligible = np.isin(ref_symbols, list(BEAT_SYMBOLS))
    ref_samples, ref_symbols = ref_samples[eligible], ref_symbols[eligible]
    y = np.array([binary_label(s, bbb_abnormal) for s in ref_symbols], dtype=object)
    mr, md = match_peaks(samples, ref_samples, fs)
    known = np.array([v is not None for v in y], dtype=bool)
    truth = np.array([v == 1 for v in y], dtype=bool)
    detected = np.zeros(len(y), dtype=bool)
    detected[mr] = True
    alert = np.zeros(len(y), dtype=bool)
    alert[mr] = predicted[md] == 1
    unmatched = np.ones(len(samples), bool)
    unmatched[md] = False
    result = dict(tp=int((truth & alert).sum()), fn=int((truth & ~alert).sum()),
                  fp=int((known & ~truth & alert).sum() + (unmatched & (predicted == 1)).sum()),
                  det_tp=int(detected.sum()), det_fn=int((~detected).sum()), det_fp=int(unmatched.sum()),
                  n_ref=int(known.sum()), n_pred=int(len(samples)),
                  missed_abnormal=int((truth & ~detected).sum()),
                  false_unmatched_alerts=int((unmatched & (predicted == 1)).sum()))
    classes = np.array([aami_class(s) for s in ref_symbols])
    for c in "SVF":
        mask = classes == c
        result[f'n_{c}'] = int(mask.sum())
        result[f'tp_{c}'] = int((mask & alert).sum())
    return result


def summarize(counts):
    """Micro-agrégation par événements ; pas de TN pour les événements sans référence."""
    total = {k: sum(c[k] for c in counts) for k in counts[0]} if counts else {}
    if not total:
        return total
    tp, fp, fn = total['tp'], total['fp'], total['fn']
    div = lambda a,b: a/b if b else float('nan')
    total.update(precision=div(tp,tp+fp), recall=div(tp,tp+fn), f1=div(2*tp,2*tp+fp+fn),
                 detection_se=div(total['det_tp'], total['det_tp']+total['det_fn']),
                 detection_ppv=div(total['det_tp'], total['det_tp']+total['det_fp']))
    for c in "SVF":
        total[f'recall_{c}'] = div(total[f'tp_{c}'], total[f'n_{c}'])
    return total
