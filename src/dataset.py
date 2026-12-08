
"""Étape 6 : construction du dataset ECG."""

import numpy as np
import pandas as pd

from src.segmentation import SegmentedBeats


def build_record_dataset(
    record: str,
    segmented: SegmentedBeats,
    features: pd.DataFrame
) -> pd.DataFrame:
    """Associe les métadonnées et les features d'un enregistrement."""

    n_beats = len(segmented.labels)

    # Vérifier la cohérence des données
    if len(features) != n_beats:
        raise ValueError(
            "Le nombre de lignes ne correspond pas aux battements."
        )

    if not features.columns.is_unique:
        raise ValueError("Noms de features dupliqués.")

    # Informations de chaque battement
    metadata = pd.DataFrame({
        "record": record,
        "sample": segmented.samples,
        "r_peak": segmented.r_peaks,
        "symbol": segmented.symbols,
        "aami": segmented.aami,
        "label": segmented.labels
    })

    # Assemblage du tableau final
    dataset = pd.concat(
        [
            metadata.reset_index(drop=True),
            features.reset_index(drop=True)
        ],
        axis=1
    )

    # Vérifications finales
    if not dataset.columns.is_unique:
        raise ValueError("Colonnes du dataset dupliquées.")

    if not dataset["label"].isin([0, 1]).all():
        raise ValueError("Labels invalides.")

    return dataset




def build_multi_record_dataset(
    records,
    data_dir,
    lead="MLII",
    preprocessing_kwargs=None,
    segmentation_kwargs=None
):
    """Construit le dataset de plusieurs enregistrements MIT-BIH.

    lead="MLII" par défaut : seule dérivation présente partout. La seconde
    dérivation change selon l'enregistrement (V1, V2, V4 ou V5) ; "both" est
    donc réservé à l'expérience comparative des dérivations.
    """

    from src.preprocessing import prepare_record
    from src.segmentation import segment_record
    from src.features import extract_all_features

    preprocessing_kwargs = preprocessing_kwargs or {}
    segmentation_kwargs = segmentation_kwargs or {}

    datasets = []

    for record in records:

        record = str(record)

        print(f"\n=== Traitement de l'enregistrement {record} ===")

        # 1. Charger et prétraiter le signal
        rec, processed = prepare_record(
            data_dir,
            record,
            lead,
            **preprocessing_kwargs
        )

        # 2. Segmenter les battements
        segmented = segment_record(
            rec,
            processed,
            **segmentation_kwargs
        )

        # 3. Extraire toutes les features
        features = extract_all_features(segmented)

        # 4. Construire le tableau de cet enregistrement
        dataset = build_record_dataset(
            record,
            segmented,
            features
        )

        print("Battements :", len(dataset))
        print("Features :", features.shape[1])

        datasets.append(dataset)

    if not datasets:
        raise ValueError("Aucun enregistrement à traiter.")

    # 5. Fusionner tous les enregistrements
    full_dataset = pd.concat(
        datasets,
        ignore_index=True
    )

    if not full_dataset.columns.is_unique:
        raise ValueError("Colonnes dupliquées.")

    return full_dataset
