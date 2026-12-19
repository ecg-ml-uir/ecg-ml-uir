
"""Étape 5 : extraction des caractéristiques des battements ECG."""

import pandas as pd
import numpy as np
from src.segmentation import SegmentedBeats


def extract_rr_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Récupère les caractéristiques RR calculées à l'étape 4."""

    features = pd.DataFrame(segmented.rr)

    if len(features) != len(segmented.labels):
        raise ValueError(
            "Nombre de features RR différent du nombre de battements."
        )

    return features





def extract_statistical_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Extrait trois features statistiques par dérivation.

    Le RMS n'est plus calculé : sur un signal centré, il est identique à
    l'écart-type (corrélation de 1,00 sur DS1).
    """

    beats = np.asarray(segmented.beats, dtype=float)

    # Uniformiser la structure :
    # (battements, échantillons, dérivations)
    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3:
        raise ValueError("Dimensions des battements invalides.")

    features = {}

    for lead in range(beats.shape[2]):
        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        features[f"{prefix}_mean"] = np.mean(x, axis=1)
        features[f"{prefix}_std"] = np.std(x, axis=1)
        features[f"{prefix}_energy"] = np.sum(x**2, axis=1)

    return pd.DataFrame(features)






def extract_morphological_features(
    segmented: SegmentedBeats
) -> pd.DataFrame:
    """Extrait deux caractéristiques morphologiques du QRS par dérivation."""

    # Utiliser le signal filtré en millivolts
    beats = np.asarray(segmented.beats_mv, dtype=float)

    # Uniformiser les dimensions :
    # (battements, échantillons, dérivations)
    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3:
        raise ValueError("Dimensions des battements invalides.")

    # Sélectionner la région de -80 ms à +80 ms autour du QRS
    qrs_mask = np.abs(segmented.time) <= 0.08

    if not np.any(qrs_mask):
        raise ValueError("Aucun échantillon dans la zone QRS.")

    features = {}

    for lead in range(beats.shape[2]):
        x = beats[:, qrs_mask, lead]
        prefix = f"lead{lead + 1}"

        # Plus grande amplitude absolue
        features[f"{prefix}_qrs_peak_abs_mv"] = np.max(
            np.abs(x), axis=1
        )

        # Différence entre le maximum et le minimum
        features[f"{prefix}_qrs_peak_to_peak_mv"] = (
            np.max(x, axis=1) - np.min(x, axis=1)
        )

    return pd.DataFrame(features)




def extract_qrs_width_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Estime la largeur du QRS à mi-amplitude, en millisecondes."""

    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    time = np.asarray(segmented.time)

    # Zone de recherche du sommet QRS
    peak_mask = np.abs(time) <= 0.08
    peak_indices = np.flatnonzero(peak_mask)

    # Zone utilisée pour estimer la ligne de base locale
    baseline_mask = (
        ((time >= -0.18) & (time <= -0.12))
        | ((time >= 0.12) & (time <= 0.18))
    )

    if len(peak_indices) == 0 or baseline_mask.sum() < 2:
        raise ValueError("Fenêtre trop courte pour estimer la largeur.")

    features = {}

    for lead in range(beats.shape[2]):
        widths = []

        for beat in beats[:, :, lead]:

            # Correction du niveau de référence local
            baseline = np.median(beat[baseline_mask])
            amplitude = np.abs(beat - baseline)

            # Sommet principal proche du repère QRS
            peak = peak_indices[
                np.argmax(amplitude[peak_indices])
            ]

            threshold = amplitude[peak] * 0.5

            # Rechercher le passage sous le seuil à gauche
            left = peak
            while left > 0 and amplitude[left] >= threshold:
                left -= 1

            # Rechercher le passage sous le seuil à droite
            right = peak
            while right < len(beat) - 1 and amplitude[right] >= threshold:
                right += 1

            # Vérifier que les deux limites ont été trouvées
            valid = (
                amplitude[left] < threshold
                and amplitude[right] < threshold
                and time[left] >= -0.15
                and time[right] <= 0.15
            )

            if valid:
                width_ms = (time[right] - time[left]) * 1000
            else:
                width_ms = np.nan

            widths.append(width_ms)

        features[f"lead{lead + 1}_qrs_half_width_ms"] = widths

    return pd.DataFrame(features)



def extract_qrs_shape_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Calcule l'aire absolue et les pentes du QRS par dérivation."""

    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    time = np.asarray(segmented.time)

    # Région centrale du QRS
    qrs_mask = np.abs(time) <= 0.08
    t_qrs = time[qrs_mask]

    # Région pour estimer la ligne de base
    baseline_mask = (
        ((time >= -0.18) & (time <= -0.12))
        | ((time >= 0.12) & (time <= 0.18))
    )

    if len(t_qrs) < 2 or baseline_mask.sum() < 2:
        raise ValueError("Fenêtre insuffisante pour les mesures QRS.")

    features = {}

    for lead in range(beats.shape[2]):

        x = beats[:, :, lead]

        # Estimer le niveau de référence de chaque battement
        baseline = np.median(
            x[:, baseline_mask], axis=1, keepdims=True
        )

        # Isoler le QRS et corriger la ligne de base
        qrs = x[:, qrs_mask] - baseline

        prefix = f"lead{lead + 1}"

        # Aire absolue en mV.s
        features[f"{prefix}_qrs_area_mv_s"] = np.trapezoid(
            np.abs(qrs), x=t_qrs, axis=1
        )

        # Variations d'amplitude par seconde
        slopes = np.diff(qrs, axis=1) / np.diff(t_qrs)

        # Pente positive maximale (mV/s)
        features[f"{prefix}_qrs_rising_slope"] = np.maximum(
            np.max(slopes, axis=1), 0
        )

        # Valeur absolue de la pente négative maximale (mV/s)
        features[f"{prefix}_qrs_falling_slope"] = np.maximum(
            -np.min(slopes, axis=1), 0
        )

    return pd.DataFrame(features)





def extract_advanced_statistical_features(
    segmented: SegmentedBeats
) -> pd.DataFrame:
    """Calcule skewness, kurtosis et entropie des amplitudes."""

    from scipy.stats import skew, kurtosis

    beats = np.asarray(segmented.beats, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3:
        raise ValueError("Dimensions des battements invalides.")

    features = {}

    for lead in range(beats.shape[2]):
        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        # Asymétrie de la distribution
        features[f"{prefix}_skewness"] = skew(
            x, axis=1, bias=False
        )

        # Kurtosis excédentaire
        features[f"{prefix}_kurtosis"] = kurtosis(
            x, axis=1, fisher=True, bias=False
        )

        # Entropie de Shannon sur un histogramme de 16 classes
        entropies = []

        for beat in x:
            counts, _ = np.histogram(beat, bins=16)

            probabilities = counts[counts > 0] / counts.sum()

            h = -np.sum(
                probabilities * np.log2(probabilities)
            )

            entropies.append(h)

        features[f"{prefix}_amplitude_entropy"] = entropies

    return pd.DataFrame(features)




def extract_frequency_features(
    segmented: SegmentedBeats
) -> pd.DataFrame:
    """Extrait cinq caractéristiques fréquentielles par dérivation."""

    from scipy.signal import welch

    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3 or beats.shape[1] < 2:
        raise ValueError("Dimensions des battements invalides.")

    # Retrouver la fréquence d'échantillonnage
    time = np.asarray(segmented.time)
    fs = 1.0 / np.mean(np.diff(time))

    features = {}

    for lead in range(beats.shape[2]):
        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        # Estimer la densité spectrale de puissance
        freqs, psd = welch(
            x,
            fs=fs,
            nperseg=min(128, x.shape[1]),
            noverlap=min(128, x.shape[1]) // 2,
            axis=1
        )

        # Analyser uniquement les fréquences de 0.5 à 40 Hz
        mask = (freqs >= 0.5) & (freqs <= 40)

        f = freqs[mask]
        power = psd[:, mask]

        total_power = np.sum(power, axis=1)

        # Éviter la division par zéro
        safe_total = np.where(
            total_power > 0, total_power, 1.0
        )

        # Part de la puissance dans trois bandes fréquentielles.
        # Les proportions ne dépendent pas de l'amplitude propre au patient.
        bands = {
            "psd_low_ratio": (0.5, 8),
            "psd_mid_ratio": (8, 20),
            "psd_high_ratio": (20, 40)
        }

        for name, (fmin, fmax) in bands.items():
            band = (f >= fmin) & (f < fmax)
            ratio = np.sum(power[:, band], axis=1) / safe_total
            ratio[total_power <= 0] = np.nan
            features[f"{prefix}_{name}"] = ratio

        # Centroïde spectral (Hz)
        centroid = np.sum(
            power * f[np.newaxis, :], axis=1
        ) / safe_total

        centroid[total_power <= 0] = np.nan

        features[f"{prefix}_spectral_centroid_hz"] = centroid

        # Entropie spectrale normalisée
        probabilities = power / safe_total[:, np.newaxis]

        log_prob = np.log2(
            np.clip(probabilities, 1e-15, None)
        )

        entropy = -np.sum(
            probabilities * log_prob, axis=1
        ) / np.log2(len(f))

        entropy[total_power <= 0] = np.nan

        features[f"{prefix}_spectral_entropy"] = entropy

    return pd.DataFrame(features)



def extract_dwt_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Calcule quatre énergies relatives DWT db4 par dérivation (A4, D4, D3, D2)."""

    import pywt

    # Signal ECG filtré en millivolts
    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3:
        raise ValueError("Dimensions des battements invalides.")

    wavelet = "db4"
    level = 4

    max_level = pywt.dwt_max_level(
        beats.shape[1],
        pywt.Wavelet(wavelet).dec_len
    )

    if max_level < level:
        raise ValueError("Fenêtre trop courte pour la DWT niveau 4.")

    features = {}

    for lead in range(beats.shape[2]):

        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        # Décomposition en ondelettes sur chaque battement
        coefficients = pywt.wavedec(
            x,
            wavelet=wavelet,
            level=level,
            axis=1,
            mode="symmetric"
        )

        # Ordre des coefficients : A4, D4, D3, D2, D1.
        # D1 (bande dyadique nominale 90-180 Hz à 360 Hz) est exclu :
        # le passe-bande 40 Hz atténue fortement cette zone, sans garantir une énergie nulle.
        names = ["a4", "d4", "d3", "d2"]

        energies = np.stack(
            [np.sum(coeff ** 2, axis=1) for coeff in coefficients[:4]],
            axis=1
        )
        total = np.sum(energies, axis=1)

        for i, name in enumerate(names):

            # Part de l'énergie de chaque niveau (indépendante de l'amplitude)
            features[f"{prefix}_dwt_{name}_ratio"] = np.divide(
                energies[:, i],
                total,
                out=np.full(len(x), np.nan),
                where=total > 0
            )

    return pd.DataFrame(features)



def extract_stft_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Extrait quatre caractéristiques STFT par dérivation."""

    from scipy.signal import stft

    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3 or beats.shape[1] < 96:
        raise ValueError("Fenêtre ECG trop courte pour cette STFT.")

    time = np.asarray(segmented.time)
    fs = 1.0 / np.mean(np.diff(time))

    features = {}

    for lead in range(beats.shape[2]):
        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        # STFT sur des segments de 96 échantillons
        freqs, times, z = stft(
            x,
            fs=fs,
            nperseg=96,
            noverlap=72,
            boundary=None,
            padded=False,
            axis=1
        )

        # Énergie relative : |STFT|²
        power = np.abs(z) ** 2

        # Bande fréquentielle étudiée
        valid = (freqs >= 0.5) & (freqs < 40)

        # Énergie par portion temporelle
        frame_power = np.sum(
            power[:, valid, :], axis=1
        )

        # Énergie totale dans la bande
        total = np.sum(frame_power, axis=1)

        # Trois bandes de fréquences
        bands = {
            "low": (0.5, 8),
            "mid": (8, 20),
            "high": (20, 40)
        }

        for name, (fmin, fmax) in bands.items():
            mask = (freqs >= fmin) & (freqs < fmax)

            band_energy = np.sum(
                power[:, mask, :], axis=(1, 2)
            )

            features[f"{prefix}_stft_{name}_ratio"] = np.divide(
                band_energy,
                total,
                out=np.full(len(x), np.nan),
                where=total > 0
            )

        # Variabilité temporelle relative de l'énergie
        mean_power = np.mean(frame_power, axis=1)
        std_power = np.std(frame_power, axis=1)

        features[f"{prefix}_stft_temporal_cv"] = np.divide(
            std_power,
            mean_power,
            out=np.full(len(x), np.nan),
            where=mean_power > 0
        )

    return pd.DataFrame(features)



def extract_cwt_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Extrait quatre caractéristiques CWT Morlet par dérivation."""

    import pywt

    beats = np.asarray(segmented.beats_mv, dtype=float)

    if beats.ndim == 2:
        beats = beats[:, :, np.newaxis]

    if beats.ndim != 3:
        raise ValueError("Dimensions des battements invalides.")

    time = np.asarray(segmented.time)
    if len(time) < 2:
        raise ValueError("Axe temporel invalide.")

    fs = 1.0 / np.mean(np.diff(time))

    # Fréquences analysées (Hz)
    frequencies = np.array([
        3, 4, 5, 6, 7,
        8, 10, 12, 15, 18,
        20, 24, 28, 32, 36, 40
    ], dtype=float)

    wavelet = "morl"

    # Conversion des fréquences en échelles CWT
    scales = (
        pywt.central_frequency(wavelet)
        * fs / frequencies
    )

    bands = {
        "low": (3, 8),
        "mid": (8, 20),
        "high": (20, 40.01)
    }

    features = {}

    for lead in range(beats.shape[2]):

        x = beats[:, :, lead]
        prefix = f"lead{lead + 1}"

        results = {
            f"{prefix}_cwt_{name}_ratio": []
            for name in bands
        }
        results[f"{prefix}_cwt_temporal_cv"] = []

        # Traiter 64 battements à la fois
        for start in range(0, len(x), 64):

            batch = x[start:start + 64]

            coeffs, _ = pywt.cwt(
                batch,
                scales,
                wavelet,
                sampling_period=1 / fs,
                method="fft",
                axis=1
            )

            power = np.abs(coeffs) ** 2

            # Énergie moyenne temporelle par échelle
            scale_energy = np.mean(power, axis=2)

            # Énergie totale des échelles étudiées
            total = np.sum(scale_energy, axis=0)

            for name, (fmin, fmax) in bands.items():

                mask = (
                    (frequencies >= fmin)
                    & (frequencies < fmax)
                )

                band_energy = np.sum(
                    scale_energy[mask], axis=0
                )

                ratio = np.divide(
                    band_energy,
                    total,
                    out=np.full(len(batch), np.nan),
                    where=total > 0
                )

                results[f"{prefix}_cwt_{name}_ratio"].extend(ratio)

            # Variation temporelle de l'énergie CWT
            temporal_energy = np.mean(power, axis=0)

            mean_energy = np.mean(temporal_energy, axis=1)
            std_energy = np.std(temporal_energy, axis=1)

            cv = np.divide(
                std_energy,
                mean_energy,
                out=np.full(len(batch), np.nan),
                where=mean_energy > 0
            )

            results[f"{prefix}_cwt_temporal_cv"].extend(cv)

        features.update(results)

    return pd.DataFrame(features)



def extract_all_features(segmented: SegmentedBeats) -> pd.DataFrame:
    """Regroupe toutes les caractéristiques de l'étape 5."""

    extractors = [
        extract_rr_features,
        extract_statistical_features,
        extract_morphological_features,
        extract_qrs_width_features,
        extract_qrs_shape_features,
        extract_advanced_statistical_features,
        extract_frequency_features,
        extract_dwt_features,
        extract_stft_features,
        extract_cwt_features,
    ]

    frames = [func(segmented) for func in extractors]

    features = pd.concat(frames, axis=1)

    if len(features) != len(segmented.labels):
        raise ValueError("Nombre de battements incohérent.")

    if not features.columns.is_unique:
        raise ValueError("Noms de features dupliqués.")

    return features
