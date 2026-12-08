"""Étape 3 : visualiser et comparer le prétraitement sur un ECG réel."""
# --- chemins du projet (ajouté par organiser_prototype1.py) ---
import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]   # racine du projet (contient src/)
for _p in (_ROOT, _ROOT / "prototype1"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# ---------------------------------------------------------------------------

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing import normalize_ecg, power_spectrum, prepare_record


def add_preprocessing_arguments(parser):
    """Options communes aux étapes 3 et 4, réutilisables dans main.py."""
    parser.add_argument('--data-dir', type=Path, default=Path('data/mitdb'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--lead', choices=['MLII', 'second', 'both'], default='MLII')
    parser.add_argument('--baseline', choices=['median', 'highpass', 'none'], default='median')
    parser.add_argument('--filter', dest='filter_method', choices=['bandpass', 'lowpass', 'none'], default='bandpass')
    parser.add_argument('--norm', choices=['zscore', 'minmax', 'none'], default='zscore')
    parser.add_argument('--low', type=float, default=.5)
    parser.add_argument('--high', type=float, default=40.)
    parser.add_argument('--order', type=int, default=4)
    parser.add_argument('--show', action='store_true', help='Afficher les figures en plus de les sauvegarder.')


def options(args):
    return {key: getattr(args, key) for key in ('baseline', 'filter_method', 'norm', 'low', 'high', 'order')}


def save_figure(fig, path, show=False):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    print(f'Figure : {path}')
    return path


def _column(x, i):
    return x if x.ndim == 1 else x[:, i]


def run(args):
    rec, result = prepare_record(args.data_dir, args.record, args.lead, **options(args))
    fs = rec['fs']
    a, b = round(args.start * fs), min(len(result.raw), round((args.start + args.duration) * fs))
    if not 0 <= a < b:
        raise ValueError('Extrait temporel hors enregistrement ou durée invalide.')
    t = np.arange(a, b) / fs
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    suffix = f'{args.record}_{args.lead}_{args.baseline}_{args.filter_method}_{args.norm}'
    for i, lead in enumerate(rec['selected_leads']):
        raw, base, corrected, filtered = [_column(x, i) for x in (result.raw, result.baseline, result.corrected, result.filtered)]
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(t, raw[a:b], label='ECG brut', lw=.9)
        ax[0].plot(t, base[a:b], label='Ligne de base estimée', lw=1.1)
        ax[0].legend(loc='upper right')
        ax[1].plot(t, corrected[a:b], lw=.9)
        ax[1].set_title('Après correction de la ligne de base')
        ax[2].plot(t, filtered[a:b], lw=.9)
        ax[2].set_title(f'Après filtrage : {args.filter_method}')
        for p in ax:
            p.set_ylabel('Amplitude (mV)'); p.grid(alpha=.2)
        ax[-1].set_xlabel('Temps (s)')
        fig.suptitle(f'ECG {args.record} – {lead} | prétraitement')
        paths.append(save_figure(fig, args.output_dir / f'etape3_signal_{suffix}_{i}.png', args.show))

        f, before = power_spectrum(raw, fs)
        _, after = power_spectrum(filtered, fs)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.semilogy(f, np.maximum(before, 1e-20), label='Brut')
        ax.semilogy(f, np.maximum(after, 1e-20), label='Filtré')
        for cutoff in (args.low, args.high, 60):
            if 0 < cutoff < fs / 2:
                ax.axvline(cutoff, ls='--', alpha=.5, label=f'{cutoff:g} Hz')
        ax.set(xlabel='Fréquence (Hz)', ylabel='DSP (mV²/Hz)', title=f'Spectre de Welch – {args.record} / {lead}')
        ax.grid(alpha=.2); ax.legend()
        paths.append(save_figure(fig, args.output_dir / f'etape3_welch_{suffix}_{i}.png', args.show))

        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        for p, method in zip(ax, ('zscore', 'minmax')):
            normalized = normalize_ecg(filtered, method)
            p.plot(t, normalized[a:b], lw=.9)
            p.set_ylabel(method); p.grid(alpha=.2)
            print(f'{lead} / {method} : moyenne={normalized.mean():.4f}, écart-type={normalized.std():.4f}, '
                  f'min={normalized.min():.4f}, max={normalized.max():.4f}')
        ax[-1].set_xlabel('Temps (s)')
        fig.suptitle(f'Comparaison des normalisations – {args.record} / {lead}')
        paths.append(save_figure(fig, args.output_dir / f'etape3_normalisation_{suffix}_{i}.png', args.show))
    return result, paths


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_preprocessing_arguments(parser)
    parser.add_argument('--record', default='208')
    parser.add_argument('--start', type=float, default=60.)
    parser.add_argument('--duration', type=float, default=10.)
    return parser


if __name__ == '__main__':
    run(build_parser().parse_args())
