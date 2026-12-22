"""Point d'entrée unique du projet : prototypes 1, 2 et 3 réunis dans un seul pipeline (argparse).

Exemples (depuis la racine du projet, environnement .venv activé) :

    python main.py                                   # baseline, régression logistique
    python main.py --model logreg knn svm rf xgb         # plusieurs modèles
    python main.py --norm minmax --model rf          # une seule option change
    python main.py --pre 0.2 --post 0.4              # autre fenêtre autour du pic R
    python main.py --features rr morpho              # seulement certaines familles de features
    python main.py --lead both                       # MLII + seconde dérivation
    python main.py --min-recall 0.8                  # seuil choisi sur DS1 avec recall >= 80 %
    python main.py --dim-red pca --k 8               # prototype 2 : PCA à 8 composantes
    python main.py --dim-red anova --k 10            # prototype 2 : 10 features choisies par ANOVA
    python main.py --peaks nk_neurokit               # prototype 3 : pics R détectés (point 4)
    python main.py --peaks nk_neurokit --labels kmeans   # points 5-6 : labels issus du clustering
    python main.py --model vote stacking             # ensembling (point 5)
    python main.py --feature-set lit15               # jeu de 15 variables tiré de la littérature
    python main.py --feature-set all37               # les 37 variables seules (sans onde P ni PR)
    (par défaut : clin44 = 37 variables + onde P, intervalle PR, gabarits du patient, le modèle final)
    python main.py --help                            # toutes les options

Protocole : validation croisée par patient sur DS1 par défaut.
Le test DS2 est facultatif (--final-test), après gel de la configuration ;
le test strict exclut 202.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.models import MODEL_NAMES
from src.rpeak import NEUROKIT_METHODS
from src.unified import ENSEMBLES
from src.pipeline import FAMILIES
from src.reduction import REDUCTION_METHODS, make_reducer


def build_parser():
    p = argparse.ArgumentParser(
        description="Classification des battements ECG (MIT-BIH) : normal / anormal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("Données")
    g.add_argument("--data-dir", type=Path, default=Path("data/mitdb"), help="dossier des fichiers .hea/.dat/.atr")
    g.add_argument("--output-dir", type=Path, default=Path("outputs/main"), help="dossier des résultats")
    g.add_argument("--lead", choices=["MLII", "second", "both"], default="MLII",
                   help="dérivation : MLII, la seconde (V1/V2/V4/V5) ou les deux")

    g = p.add_argument_group("Prétraitement (étape 3)")
    g.add_argument("--baseline", choices=["median", "highpass", "none"], default="median",
                   help="retrait de la ligne de base")
    g.add_argument("--filter", dest="filter_method", choices=["bandpass", "lowpass", "none"], default="bandpass",
                   help="filtre Butterworth (aller-retour, sans déphasage)")
    g.add_argument("--low", type=float, default=0.5, help="fréquence de coupure basse (Hz)")
    g.add_argument("--high", type=float, default=40.0, help="fréquence de coupure haute (Hz)")
    g.add_argument("--order", type=int, default=4, help="ordre du filtre")
    g.add_argument("--norm", choices=["zscore", "minmax", "none"], default="zscore",
                   help="normalisation par enregistrement")

    g = p.add_argument_group("Segmentation (étape 4)")
    g.add_argument("--pre", type=float, default=0.25, help="secondes avant le pic R")
    g.add_argument("--post", type=float, default=0.45, help="secondes après le pic R")
    g.add_argument("--search", type=float, default=0.05, help="demi-largeur de recalage du pic R (s)")
    g.add_argument("--rr-local", type=int, default=10, help="nombre de battements pour le RR local")
    g.add_argument("--no-align", action="store_true", help="ne pas recaler le pic R")
    g.add_argument("--bbb-abnormal", action="store_true",
                   help="compter les blocs de branche (L, R) comme anormaux (AAMI : normaux)")

    g = p.add_argument_group("Features (étape 5)")
    g.add_argument("--features", nargs="+", default=["all"], choices=["all"] + list(FAMILIES),
                   help="familles de features à utiliser")

    g = p.add_argument_group("Réduction de dimension (prototype 2)")
    g.add_argument("--dim-red", choices=["none"] + list(REDUCTION_METHODS), default="none",
                   help="pca, sélection anova / mi (filtre), rfe (wrapper), rf (importance du Random Forest)")
    g.add_argument("--k", type=float, default=None,
                   help="nombre de composantes ou de features gardées (PCA : un nombre < 1 = part de variance)")

    g = p.add_argument_group("Sans annotations (prototype 3)")
    g.add_argument("--peaks", choices=["annotated", "pan_tompkins"] + [f"nk_{m}" for m in NEUROKIT_METHODS],
                   default="annotated",
                   help="pics R : annotés (prototypes 1-2) ou détectés automatiquement (Pan-Tompkins, NeuroKit2)")
    g.add_argument("--labels", choices=["expert", "kmeans", "cah", "dbscan"], default="expert",
                   help="labels d'apprentissage : experts, ou pseudo-labels issus du clustering")
    g.add_argument("--k-clusters", type=int, default=2, help="nombre de groupes pour kmeans / cah")
    g.add_argument("--dominant-share", type=float, default=.15, help="part minimale du groupe local pour le considérer normal")
    g.add_argument("--feature-set", choices=["all37", "lit15", "clin44"], default=None,
                   help="clin44 (défaut, modèle final) : les 37 + 7 variables cliniques (onde P, intervalle PR, "
                        "gabarits du patient) ; all37 : les 37 variables ; lit15 : 15 variables de la littérature. "
                        "Avec --lead both, le défaut est all37.")

    g = p.add_argument_group("Modèles et évaluation (étape 7)")
    g.add_argument("--model", nargs="+", default=["logreg"], choices=MODEL_NAMES + ENSEMBLES + ["all"],
                   help="modèle(s) à entraîner ; vote et stacking = ensembles (point 5)")
    g.add_argument("--balance", choices=["weights", "smote", "none"], default="weights",
                   help="gestion du déséquilibre des classes")
    g.add_argument("--cv", type=int, default=5, help="plis de la validation croisée par patient sur DS1 (0 = aucune)")
    g.add_argument("--min-recall", type=float, default=None,
                   help="choisir le seuil sur DS1 pour garder ce recall minimum (nécessite --cv)")

    g = p.add_argument_group("Exécution")
    g.add_argument("--final-test", action="store_true", help="autoriser explicitement le test DS2 après gel des choix")
    g.add_argument("--jobs", type=int, default=-1, help="cœurs utilisés pour construire les datasets (-1 = tous)")
    g.add_argument("--no-cache", action="store_true", help="tout recalculer sans utiliser outputs/cache")
    g.add_argument("--name", default=None, help="nom de l'expérience (sinon généré à partir des options)")
    g.add_argument("--save-model", type=Path, help="enregistrer un modèle entraîné uniquement sur DS1")
    g.add_argument("--model-file", type=Path, help="modèle Joblib LOCAL de confiance, déjà entraîné")
    g.add_argument("--predict-record", type=Path, help="enregistrement WFDB sans extension, sans .atr requis")
    g.add_argument("--alert-per-hour", type=float, default=None,
                   help="seuil du verdict par ECG (battements anormaux par heure) ; défaut : choisi sur DS1")
    g.add_argument("--external-dir", type=Path, help="base externe WFDB avec RECORDS ; aucun réentraînement")
    return p


def options_from_args(args):
    preprocessing = {"baseline": args.baseline, "filter_method": args.filter_method, "norm": args.norm,
                     "low": args.low, "high": args.high, "order": args.order}
    segmentation = {"pre": args.pre, "post": args.post, "search_seconds": args.search,
                    "local_window": args.rr_local, "align": not args.no_align, "bbb_abnormal": args.bbb_abnormal}
    return preprocessing, segmentation


def auto_name(args):
    parts = [args.lead, args.baseline, args.filter_method, args.norm, f"w{args.pre:g}-{args.post:g}",
             "+".join(args.features), args.balance]
    if args.no_align:
        parts.append("noalign")
    if args.bbb_abnormal:
        parts.append("bbb")
    if args.dim_red != "none":
        parts.append(f"{args.dim_red}{args.k:g}")
    return "_".join(parts)


def default_feature_set(args):
    """Modèle final : clin44 (choisi sur DS1, confirmé sur INCART) ; all37 pour deux dérivations."""
    if args.feature_set is not None:
        return args.feature_set
    return "all37" if args.lead == "both" else "clin44"


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.feature_set = default_feature_set(args)
    if args.predict_record or args.external_dir:
        if args.model_file is None or (args.predict_record and args.external_dir):
            raise SystemExit("Fournir --model-file et exactement une action : --predict-record ou --external-dir.")
        from src.inference import load_artifact, predict_record, external_evaluation
        artifact = load_artifact(args.model_file)
        if args.predict_record:
            import json as _json
            res, verdict = predict_record(artifact, args.predict_record, with_verdict=True,
                                          alert_per_hour=args.alert_per_hour)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            res.to_csv(args.output_dir / "predictions.csv", index=False)
            (args.output_dir / "verdict.json").write_text(_json.dumps(verdict, indent=2, ensure_ascii=False))
            print(f"\nECG {args.predict_record.name} : {verdict['duration_min']} min, {verdict['beats']} battements, "
                  f"{verdict['abnormal_beats']} anormaux ({verdict['abnormal_per_hour']:.0f}/h, "
                  f"seuil {verdict['alert_per_hour']:.0f}/h)")
            print("VERDICT :", verdict["verdict"], "\n(alerte de dépistage, pas un diagnostic)\n")
        else:
            res = external_evaluation(artifact, args.external_dir, args.output_dir, jobs=args.jobs)
        print(res.head().to_string(index=False))
        return res
    if args.model_file:
        raise SystemExit("--model-file nécessite --predict-record ou --external-dir.")
    if args.feature_set in ("lit15", "clin44") and args.lead == "both":
        raise SystemExit(f"{args.feature_set} est défini pour une seule dérivation, utilisez MLII ou second.")
    if args.min_recall is not None and not 0 < args.min_recall <= 1:
        raise SystemExit("--min-recall doit être dans ]0,1].")
    if args.min_recall is not None and args.cv < 2:
        raise SystemExit("--min-recall a besoin de la validation croisée (--cv 5) pour choisir le seuil sur DS1.")
    models = MODEL_NAMES + ENSEMBLES if "all" in args.model else args.model
    reducer = None
    if args.dim_red != "none":
        if args.k is None:
            raise SystemExit("--dim-red a besoin de --k (nombre de composantes ou de features).")
        if args.k <= 0 or (args.k < 1 and args.dim_red != "pca") or (args.k >= 1 and not args.k.is_integer()):
            raise SystemExit("--k doit être une dimension entière positive ou une fraction PCA dans ]0,1[.")
        k = args.k if (args.dim_red == "pca" and args.k < 1) else int(args.k)
        reducer = make_reducer(args.dim_red, k)
    preprocessing, segmentation = options_from_args(args)
    from hashlib import sha256
    config_key = sha256(json.dumps({k: str(v) for k,v in vars(args).items() if k not in ("name", "output_dir")},
                                   sort_keys=True).encode()).hexdigest()[:10]
    name = args.name or "_".join([auto_name(args), args.peaks, args.labels, args.feature_set, "+".join(models), config_key])

    t0 = time.time()
    from src.unified import run
    res = run(name, models, args.peaks, args.labels, args.feature_set, reducer, args.k_clusters,
              args.cv, args.final_test, args.data_dir, args.jobs, lead=args.lead,
              preprocessing=preprocessing, segmentation=segmentation, families=args.features,
              balance=args.balance, use_cache=not args.no_cache, min_recall=args.min_recall,
              dominant_share=args.dominant_share, save_model=args.save_model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{name}.csv"
    res.to_csv(csv_path, index=False)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output_dir / f"{name}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    cols = ["protocole", "model", "f1", "recall", "precision", "specificity", "balanced_acc", "roc_auc",
            "recall_S", "recall_V", "recall_F"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        if not res.empty:
            print("\n" + res.reindex(columns=cols).round(3).to_string(index=False))
    print(f"\nRésultats : {csv_path}   ({time.time() - t0:.0f} s)")
    return res


if __name__ == "__main__":
    main()
