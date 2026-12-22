"""Lecture de la base MIT-BIH et définition des classes (norme AAMI EC57).

Ce module sera réutilisé par toutes les étapes suivantes.
"""
from pathlib import Path

import numpy as np
import wfdb

# --- Signification des symboles d'annotation de MIT-BIH
SYMBOL_MEANING = {
    "N": "battement normal",
    "L": "bloc de branche gauche",
    "R": "bloc de branche droit",
    "e": "échappement auriculaire",
    "j": "échappement jonctionnel (nodal)",
    "A": "extrasystole auriculaire",
    "a": "extrasystole auriculaire aberrante",
    "J": "extrasystole jonctionnelle (nodale)",
    "S": "extrasystole supraventriculaire",
    "V": "extrasystole ventriculaire (PVC)",
    "E": "échappement ventriculaire",
    "F": "fusion ventriculaire + normal",
    "/": "battement stimulé (pacemaker)",
    "f": "fusion stimulé + normal",
    "Q": "battement non classable",
    "+": "changement de rythme (pas un battement)",
    "~": "changement de qualité du signal (pas un battement)",
    "|": "artefact isolé (pas un battement)",
    "!": "onde de flutter ventriculaire (pas un battement)",
    "x": "onde P non conduite (pas un battement)",
    '"': "commentaire (pas un battement)",

    "[": "début de fibrillation ventriculaire (pas un battement)",
    "]": "fin de fibrillation ventriculaire (pas un battement)",
}

# --- Regroupement des symboles de battements en 5 classes AAMI
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal et assimilés
    "A": "S", "a": "S", "J": "S", "S": "S",             # ectopique supraventriculaire
    "V": "V", "E": "V",                                 # ectopique ventriculaire
    "F": "F",                                           # fusion
    "/": "Q", "f": "Q", "Q": "Q",                       # stimulé ou inconnu
}
BEAT_SYMBOLS = set(AAMI_MAP)          # tout le reste (+, ~, |, ...) n'est pas un battement
BBB_SYMBOLS = {"L", "R"}              # blocs de branche

# --- Enregistrements avec pacemaker : exclus (recommandation AAMI)
PACED_RECORDS = ["102", "104", "107", "217"]

# --- Découpage inter-patient de de Chazal et al. (2004)
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]   # apprentissage
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]   # test

# --- Patients : 48 enregistrements pour 47 patients.
# Les enregistrements 201 et 202 viennent du même patient (même bande analogique, cf. PhysioNet).
# Le découpage de de Chazal met 201 dans DS1 et 202 dans DS2 : on le garde comme référence
# (comparaison avec la littérature) et on ajoute un test « strict » sans 202.
SAME_PATIENT = {"202": "201"}
DS2_STRICT = [r for r in DS2 if r != "202"]   # 21 patients jamais vus pendant l'apprentissage


def patient_id(record):
    """Identifiant du patient d'un enregistrement (202 -> 201, sinon le numéro lui-même)."""
    record = str(record)
    return SAME_PATIENT.get(record, record)


def list_records(data_dir):
    """Noms des enregistrements présents dans le dossier (d'après les fichiers .hea)."""
    return sorted(p.stem for p in Path(data_dir).glob("*.hea") if p.stem.isdigit())


def load_annotations(data_dir, record):
    """Positions (en échantillons) et symboles des annotations, sous forme de tableaux numpy."""

    ann = wfdb.rdann(str(Path(data_dir) / record), "atr")
    return np.asarray(ann.sample), np.asarray(ann.symbol)


def load_header(data_dir, record):
    """En-tête seulement (rapide) : fréquence, noms des dérivations, nombre d'échantillons."""
    h = wfdb.rdheader(str(Path(data_dir) / record))
    return {"fs": float(h.fs), "sig_names": list(h.sig_name), "n_samples": h.sig_len}


def load_record(data_dir, record, annotations=True):
    """Signal en mV, annotations facultatives (inférence sans fichier .atr)."""
    path = str(Path(data_dir) / record)
    rec = wfdb.rdrecord(path)
    samples, symbols = (load_annotations(data_dir, record) if annotations else
                        (np.array([], dtype=int), np.array([], dtype=str)))
    return {"record": record, "fs": float(rec.fs), "signals": rec.p_signal,
            "sig_names": list(rec.sig_name), "ann_samples": samples, "ann_symbols": symbols}


def lead_indices(sig_names, lead="MLII"):
    """Colonnes à utiliser : 'MLII', 'second' (l'autre dérivation) ou 'both'. None si MLII est absente."""
    if "MLII" not in sig_names:
        return None
    mlii = sig_names.index("MLII")
    other = 1 - mlii
    return {"MLII": [mlii], "second": [other], "both": [mlii, other]}[lead]


def aami_class(symbol):
    """Classe AAMI (N, S, V, F ou Q) d'un symbole ; None si ce n'est pas un battement."""
    return AAMI_MAP.get(symbol)



def binary_label(symbol, bbb_abnormal=False):
    """0 = normal, 1 = anormal (S, V, F), None = exclu (classe Q ou pas un battement).

    bbb_abnormal=True : les blocs de branche (L, R) sont comptés comme anormaux
    (logique clinique) au lieu de normaux (logique AAMI).
    """
    c = AAMI_MAP.get(symbol)
    if c is None or c == "Q":
        return None
    if bbb_abnormal and symbol in BBB_SYMBOLS:
        return 1
    return 0 if c == "N" else 1