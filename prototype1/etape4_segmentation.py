"""Étape 4 : fenêtres ECG alignées, comparaison par classe et intervalles RR."""
# --- chemins du projet (ajouté par organiser_prototype1.py) ---
import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]   # racine du projet (contient src/)
for _p in (_ROOT, _ROOT / "prototype1"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# ---------------------------------------------------------------------------

import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etape3_pretraitement import add_preprocessing_arguments, options, save_figure
from src.preprocessing import prepare_record
from src.data_loader import PACED_RECORDS
from src.segmentation import segment_record


COLORS = {'N': '#5b7083', 'S': '#e67e22', 'V': '#c0392b', 'F': '#8e44ad'}


def add_segmentation_arguments(parser):
    parser.add_argument('--pre', type=float, default=.25)
    parser.add_argument('--post', type=float, default=.45)
    parser.add_argument('--search', type=float, default=.05, help='Demi-largeur de recalage (secondes).')
    parser.add_argument('--rr-local', type=int, default=10)
    parser.add_argument('--no-align', action='store_true')
    parser.add_argument('--bbb-abnormal', action='store_true')


def _waveforms(result, indices):
    b = result.beats[indices]
    return b if b.ndim == 2 else b[:, :, 0]


def run(args):
    if args.max_beats < 1:
        raise ValueError('--max-beats doit être positif.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    all_results, paths = {}, []
    collected = {c: [] for c in COLORS}
    rows = []
    for record in dict.fromkeys(args.records):
        if record in PACED_RECORDS:
            raise ValueError(f'Enregistrement {record} exclu selon étape 2.')
        rec, processed = prepare_record(args.data_dir, record, args.lead, **options(args))
        params = dict(pre=args.pre, post=args.post, search_seconds=args.search,
                      local_window=args.rr_local, bbb_abnormal=args.bbb_abnormal)
        aligned = segment_record(rec, processed, align=not args.no_align, **params)
        original = segment_record(rec, processed, align=False, **params)
        all_results[record] = aligned
        shifts = (aligned.r_peaks - aligned.samples) / rec['fs'] * 1000
        print(f'{record} : {len(aligned.labels)} fenêtres, {aligned.excluded_q} Q, '
              f'{aligned.excluded_edges} bords exclus ; classes {dict(Counter(aligned.aami))}')
        print(f'  Décalage absolu médian : {np.median(np.abs(shifts)):.2f} ms' if len(shifts) else '  Aucun battement retenu.')
        for c in COLORS:
            ids = np.flatnonzero(aligned.aami == c)
            if len(ids):
                chosen = rng.choice(ids, min(len(ids), args.max_beats), replace=False)
                collected[c].extend(_waveforms(aligned, chosen))
        frame = pd.DataFrame(dict(record=record, sample=aligned.samples, r_peak=aligned.r_peaks,
                                  symbol=aligned.symbols, aami=aligned.aami, label=aligned.labels,
                                  **aligned.rr))
        rows.append(frame)

        # Comparaison des mêmes battements, N si possible, en favorisant les décalages visibles.
        _, ai, oi = np.intersect1d(aligned.samples, original.samples, return_indices=True)
        n_mask = aligned.aami[ai] == 'N'
        if n_mask.any():
            ai, oi = ai[n_mask], oi[n_mask]
        common_class = 'N' if n_mask.any() else 'classes disponibles'
        ranking = np.argsort(-np.abs(shifts[ai]), kind='stable')[:args.max_beats]
        ai, oi = ai[ranking], oi[ranking]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
        for ax, result, ids, title in zip(axes, (original, aligned), (oi, ai), ('Annotations brutes', 'Après recalage' if not args.no_align else 'Recalage désactivé')):
            w = _waveforms(result, ids)
            if len(w):
                ax.plot(result.time, w.T, color='#54758b', alpha=.18, lw=.8)
                ax.plot(result.time, w.mean(axis=0), color='#263d50', lw=2, label='Moyenne')
                ax.legend()
            ax.axvline(0, color='black', ls='--', lw=.9)
            ax.set(title=title, xlabel='Temps relatif (s)'); ax.grid(alpha=.2)
        axes[0].set_ylabel('Amplitude' + (' (mV)' if args.norm == 'none' else ' normalisée'))
        fig.suptitle(f'{record} / {rec["selected_leads"][0]} — mêmes battements ({common_class}), plus grands décalages')
        paths.append(save_figure(fig, args.output_dir / f'etape4_alignement_{record}.png', args.show))

    if not all_results:
        raise ValueError('Choisir au moins un enregistrement.')
    times = next(iter(all_results.values())).time
    if any(not np.array_equal(times, result.time) for result in all_results.values()):
        raise ValueError('Fréquences différentes : comparer les classes séparément ou rééchantillonner.')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (c, color) in zip(axes.flat, COLORS.items()):
        w = np.asarray(collected[c])
        if len(w):
            w = w[rng.choice(len(w), min(len(w), args.max_beats), replace=False)]
            ax.plot(times, w.T, color=color, alpha=.17, lw=.8)
            ax.plot(times, w.mean(axis=0), color=color, lw=2, label='Moyenne')
            ax.legend()
        else:
            ax.text(.5, .5, 'Classe absente', ha='center', transform=ax.transAxes)
        ax.axvline(0, color='black', ls='--', lw=.9)
        ax.set(title=f'Classe {c} ({len(w)} exemples)', xlabel='Temps relatif (s)',
               ylabel='Amplitude' + (' (mV)' if args.norm == 'none' else ' normalisée'))
        ax.grid(alpha=.2)
    fig.suptitle('Battements superposés par classe AAMI — première dérivation sélectionnée')
    paths.append(save_figure(fig, args.output_dir / 'etape4_battements_classes.png', args.show))

    table = pd.concat(rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data, labels = [], []
    for c in COLORS:
        vals = table.loc[table.aami == c, 'rr_prev'].dropna().to_numpy()
        if len(vals):
            data.append(vals); labels.append(c)
    if data:
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(np.arange(1, len(labels)+1), labels)
    ax.set(xlabel='Classe AAMI', ylabel='RR précédent (s)', title='Distribution des RR précédents (valeurs extrêmes non tracées)')
    ax.grid(alpha=.2)
    paths.append(save_figure(fig, args.output_dir / 'etape4_rr_classes.png', args.show))
    table.to_csv(args.output_dir / 'etape4_rr.csv', index=False)
    print(f'Table RR : {len(table)} battements ; {args.output_dir / "etape4_rr.csv"}')
    return all_results, table, paths


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_preprocessing_arguments(parser)
    add_segmentation_arguments(parser)
    parser.add_argument('--records', nargs='+', default=['208', '209'], help='208 : V/F ; 209 : S (DS1).')
    parser.add_argument('--max-beats', type=int, default=80)
    return parser


if __name__ == '__main__':
    run(build_parser().parse_args())
