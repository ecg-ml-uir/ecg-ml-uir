"""Étape 2 : classes AAMI et comptage des battements sur toute la base MIT-BIH."""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import (AAMI_MAP, BEAT_SYMBOLS, DS1, DS2, PACED_RECORDS, SYMBOL_MEANING,
                             aami_class, binary_label, list_records, load_annotations, load_header)

DATA_DIR = Path("data/mitdb")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 200)

# 1) Liste des enregistrements
records = list_records(DATA_DIR)
print(f"Nombre d'enregistrements trouvés : {len(records)}")
print(records, "\n")

# 2) Parcourir tous les enregistrements : symboles et infos par enregistrement
all_symbols = Counter()
rows = []
for r in records:
    samples, symbols = load_annotations(DATA_DIR, r)
    header = load_header(DATA_DIR, r)
    all_symbols.update(symbols.tolist())

    classes = Counter(aami_class(s) for s in symbols if s in BEAT_SYMBOLS)
    rows.append({
        "record": r,
        "derivations": "+".join(header["sig_names"]),

        "MLII": "MLII" in header["sig_names"],
        "pacemaker": r in PACED_RECORDS,
        "split": "DS1 (train)" if r in DS1 else ("DS2 (test)" if r in DS2 else "exclu"),
        "annotations": len(symbols),
        "battements": int(sum(classes.values())),
        **{c: classes.get(c, 0) for c in ["N", "S", "V", "F", "Q"]},
    })
per_record = pd.DataFrame(rows)

# 3) Tableau des symboles : signification, classe AAMI, effectif
sym_table = pd.DataFrame([
    {"symbole": s, "signification": SYMBOL_MEANING.get(s, "?"),
     "classe AAMI": AAMI_MAP.get(s, "-"), "effectif": n}
    for s, n in all_symbols.most_common()
])
print("=== Tous les symboles de la base ===")
print(sym_table.to_string(index=False))
n_beats = sym_table.loc[sym_table["classe AAMI"] != "-", "effectif"].sum()
print(f"\nTotal annotations : {sum(all_symbols.values())}  |  dont battements : {n_beats}  |  "
      f"non-battements : {sum(all_symbols.values()) - n_beats}\n")

# 4) Après exclusion des enregistrements avec pacemaker et de la classe Q
kept = per_record[~per_record["pacemaker"]]
totals = kept[["N", "S", "V", "F", "Q"]].sum()
print(f"=== Après exclusion des pacemakers ({len(kept)} enregistrements) ===")
print(totals.to_string())
n_normal, n_abnormal = int(totals["N"]), int(totals[["S", "V", "F"]].sum())
print(f"\nLabel binaire : normal (0) = {n_normal}   anormal (1) = {n_abnormal}   "
      f"-> {n_abnormal / (n_normal + n_abnormal) * 100:.1f} % d'anormaux")
print(f"(classe Q exclue : {int(totals['Q'])} battements)\n")

# 5) Vérification de binary_label sur quelques symboles

print("=== Test de binary_label ===")
for s in ["N", "L", "R", "A", "V", "F", "/", "+"]:
    print(f"  {s!r:5} AAMI={str(aami_class(s)):5} label={binary_label(s)}  "
          f"label (blocs de branche anormaux)={binary_label(s, bbb_abnormal=True)}")

# 6) Découpage DS1 / DS2
print("\n=== Découpage inter-patient ===")
split_table = kept.groupby("split")[["battements", "N", "S", "V", "F"]].sum()
split_table["% anormaux"] = (split_table[["S", "V", "F"]].sum(axis=1) /
                             split_table[["N", "S", "V", "F"]].sum(axis=1) * 100).round(1)
print(split_table.to_string(), "\n")

# 7) Enregistrements les plus anormaux et dérivations
kept = kept.assign(pct_anormal=(kept[["S", "V", "F"]].sum(axis=1) /
                                kept[["N", "S", "V", "F"]].sum(axis=1) * 100).round(1))
print("=== Les 8 enregistrements les plus anormaux ===")
print(kept.sort_values("pct_anormal", ascending=False)
      .head(8)[["record", "split", "battements", "N", "S", "V", "F", "pct_anormal"]].to_string(index=False))
print("\n=== Dérivations présentes ===")
print(per_record["derivations"].value_counts().to_string())

per_record.to_csv(OUT / "etape2_comptage_par_enregistrement.csv", index=False)
sym_table.to_csv(OUT / "etape2_symboles.csv", index=False)

# 8) Figures
COL = {"N": "#5b7083", "S": "#e67e22", "V": "#c0392b", "F": "#8e44ad"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 2.6]})
bars = axes[0].bar(["N", "S", "V", "F"], totals[["N", "S", "V", "F"]], color=[COL[c] for c in "NSVF"])
for b, v in zip(bars, totals[["N", "S", "V", "F"]]):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f"{int(v)}", ha="center", va="bottom", fontsize=8)
axes[0].set_title("Battements par classe AAMI (44 enregistrements)")
axes[0].set_ylabel("Nombre de battements")


prop = kept.set_index("record")[["N", "S", "V", "F"]]
prop = prop.div(prop.sum(axis=1), axis=0) * 100
prop.plot(kind="bar", stacked=True, ax=axes[1], color=[COL[c] for c in "NSVF"], width=0.85)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
axes[1].set_title("Composition de chaque enregistrement (%)")
axes[1].set_ylabel("%")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", labelsize=7)
plt.tight_layout()
plt.savefig(OUT / "etape2_classes.png", dpi=150)
plt.show()