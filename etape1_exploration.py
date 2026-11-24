"""Étape 1 : explorer un enregistrement MIT-BIH."""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

DATA_DIR = Path("data/mitdb")
RECORD = "208"            # enregistrement riche en battements V et F

# 1) Vérifier que les données sont bien là

if not (DATA_DIR / f"{RECORD}.hea").exists():
    raise FileNotFoundError(f"{DATA_DIR / (RECORD + '.hea')} introuvable : vérifie le dossier data/mitdb")

# 2) Lire le signal et les annotations
rec = wfdb.rdrecord(str(DATA_DIR / RECORD))
ann = wfdb.rdann(str(DATA_DIR / RECORD), "atr")

fs = rec.fs                          # fréquence d'échantillonnage
signal = rec.p_signal                # valeurs en mV, tableau (n_échantillons, n_dérivations)
samples = np.asarray(ann.sample)     # positions des annotations (en échantillons)
symbols = np.asarray(ann.symbol)     # symboles : liste Python -> tableau numpy

print("=== Informations sur l'enregistrement", RECORD, "===")
print("Fréquence d'échantillonnage :", fs, "Hz")
print("Dérivations                 :", rec.sig_name)
print("Forme du signal             :", signal.shape)
print("Durée                       :", signal.shape[0] / fs / 60, "minutes")
print("Nombre d'annotations        :", len(samples))
print("Symboles et effectifs       :", Counter(symbols.tolist()).most_common())


# 3) Afficher les 10 premières annotations : position (échantillon et secondes) + symbole
print("\n=== 10 premières annotations ===")
for s, sym in list(zip(samples, symbols))[:10]:
    print(f"échantillon {s:6d}  ->  {s / fs:6.2f} s   symbole : {sym}")

# 4) Tracer 10 secondes des deux dérivations avec les annotations
debut, duree = 60, 10                         # en secondes
a, b = int(debut * fs), int((debut + duree) * fs)
t = np.arange(a, b) / fs

fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
for k, ax in enumerate(axes):
    ax.plot(t, signal[a:b, k], lw=0.8)
    ax.set_ylabel(f"{rec.sig_name[k]} (mV)")

couleurs = {"N": "gray", "V": "red", "A": "orange", "F": "purple"}
dans_fenetre = (samples >= a) & (samples < b)
for s, sym in zip(samples[dans_fenetre], symbols[dans_fenetre]):
    c = couleurs.get(sym, "blue")
    axes[0].axvline(s / fs, color=c, alpha=0.4)
    axes[0].text(s / fs, axes[0].get_ylim()[1], sym, color=c, ha="center", fontweight="bold")

axes[1].set_xlabel("Temps (s)")
fig.suptitle(f"Enregistrement {RECORD} : {duree} s de signal et annotations")
Path("outputs").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("outputs/etape1_signal.png", dpi=150)
plt.show()