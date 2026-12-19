"""Génère le rapport Markdown et les figures à partir des seuls CSV disponibles.
Exécuter après chaque phase si nécessaire : python generate_revision_report.py.
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P=Path("outputs/revision")
def read(name):
    p=P/name
    try:return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:return pd.DataFrame()
def doc_table(df, cols):
    df=df[[c for c in cols if c in df]]
    if df.empty:return "*Calcul non encore disponible.*"
    def fmt(v):
        if pd.isna(v):return "—"
        if isinstance(v,(float,np.floating)):return f"{v:.3f}"
        return str(v)
    return "\n".join(["| "+" | ".join(df.columns)+" |","| "+" | ".join(["---"]*len(df.columns))+" |"]+["| "+" | ".join(fmt(x) for x in row)+" |" for row in df.itertuples(index=False,name=None)])
def plot_scores(df, path, index="config"):
    if df.empty:return
    groups=list(dict.fromkeys(df[index])); models=list(dict.fromkeys(df.model))
    fig,ax=plt.subplots(figsize=(max(8,len(groups)*.64),5))
    width=.8/len(models)
    for i,model in enumerate(models):
        g=df[df.model==model].drop_duplicates(index).set_index(index).reindex(groups)
        x=np.arange(len(groups))+(i-(len(models)-1)/2)*width
        ax.bar(x,g.f1_mean_folds,width,yerr=g.f1_std_folds,capsize=2,label=model)
    ax.set(xticks=np.arange(len(groups)),xticklabels=groups,ylabel="F1 moyen des plis ± écart-type",ylim=(0,1.1))
    ax.tick_params(axis="x",labelrotation=55);ax.legend();fig.tight_layout();fig.savefig(P/path,dpi=160);plt.close(fig)

def main():
    c=read("p1/comparaison_candidats.csv");m=read("p1/comparaison_modeles.csv")
    old=read("historique/p1_cv_ds1_avant.csv");d=read("p1/audit_empirique.csv");corr=read("p1/paires_correlees.csv")
    b=read("blocs/comparaison.csv");s=read("p2/recherche_ds1.csv");m2=read("p2/comparaison_modeles.csv");f=read("test_final/metriques.csv")
    folds=read("p1/retenu_cinq_folds.csv")
    p1=json.loads((P/"p1/choix.json").read_text(encoding="utf-8")) if (P/"p1/choix.json").exists() else None
    p2=json.loads((P/"p2/choix.json").read_text(encoding="utf-8")) if (P/"p2/choix.json").exists() else None
    def measure(df,config,model,metric):
        row=df[(df.config==config)&(df.model==model)] if not df.empty else df
        return f"{row.iloc[0][metric]:.3f}" if not row.empty else "n/d"
    alt_text=f"Le candidat sans dépendances permet de tester la réduction à 32 variables. F1 moyen : {measure(c,'reference','logreg','f1_mean_folds')} (référence) contre {measure(c,'sans_dependances','logreg','f1_mean_folds')} (32) ; dispersion : {measure(c,'reference','logreg','f1_std_folds')} contre {measure(c,'sans_dependances','logreg','f1_std_folds')}. Pour le candidat RR relatifs + QRS, F1 OOF : {measure(c,'rr_relatifs_qrs','logreg','f1')}, dispersion : {measure(c,'rr_relatifs_qrs','logreg','f1_std_folds')}, rappel F : {measure(c,'rr_relatifs_qrs','logreg','recall_F')}. La règle de décision est appliquée sans consulter DS2."
    worst=folds[folds.model=="xgb"].nsmallest(2,"f1") if not folds.empty else folds
    stability_text="Plis XGBoost les plus difficiles : "+", ".join(f"{int(r.fold)} (F1 {r.f1:.3f}; S={int(r.n_S)}, V={int(r.n_V)}, F={int(r.n_F)})" for r in worst.itertuples()) if not worst.empty else "Résultats par pli non disponibles."
    block_text=f"Rythme seul (logreg) : rappel S {measure(b,'seul_rr','logreg','recall_S')}, rappel F {measure(b,'seul_rr','logreg','recall_F')}. Comparaison de dispersion GroupKFold / stratifiée : XGB {measure(b,'reference','xgb','f1_std_folds')} / {measure(b,'validation_stratifiee','xgb','f1_std_folds')}, logreg {measure(b,'reference','logreg','f1_std_folds')} / {measure(b,'validation_stratifiee','logreg','f1_std_folds')}. Rappel F logreg : {measure(b,'reference','logreg','recall_F')} / {measure(b,'validation_stratifiee','logreg','recall_F')}. Le détail des sensibilités min-max, SMOTE, filtrage et fenêtre est dans le tableau : ne pas conclure à une différence significative sur le seul écart-type."
    plot_scores(c,"p1/candidats_f1.png");plot_scores(m.assign(config="37 variables"),"p1/modeles_f1.png")
    plot_scores(b,"blocs/comparaison_f1.png")
    if not s.empty:plot_scores(s,"p2/recherche_f1.png")
    path=P/"p2/loadings.csv"
    if path.exists():
        loads=pd.read_csv(path,index_col=0)
        (loads**2).to_csv(P/"p2/contributions.csv")
        fig,ax=plt.subplots(figsize=(9,11))
        mat=loads.iloc[:,:min(8,len(loads.columns))]
        im=ax.imshow(mat.to_numpy(),aspect="auto",cmap="RdBu_r",vmin=-.7,vmax=.7)
        ax.set_xticks(range(len(mat.columns)),mat.columns)
        ax.set_yticks(range(len(mat)),[x.replace("lead1_","") for x in mat.index],fontsize=7)
        ax.set_title("ACP descriptive DS1 : coefficients des composantes")
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(P/"p2/loadings.png",dpi=160);plt.close(fig)

    if not m2.empty:plot_scores(m2,"p2/modeles_f1.png")
    report=["# Rapport de révision — prototypes 1 et 2",
    "UIR, 4e année Big Data & IA. Encadrant : Pr. Alaa Zniber. Groupe : Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf.",
    "## 1. Méthode et périmètre",
    "Objectif : classer les battements normaux (N) et anormaux (S/V/F), en privilégiant la représentation et sa robustesse. La chaîne reste lecture, filtrage, normalisation, segmentation autour de R, extraction, apprentissage et évaluation. Les 37 variables historiques restent un témoin. Les ECG bruts et caches ne sont pas versionnés. Les résultats ci-dessous sont lus des CSV du recalcul ; ceux du dépôt précédent sont explicitement étiquetés historiques.",
    "Cinq modèles : régression logistique (baseline proposée), KNN, SVM RBF (max. 20 000 exemples d'entraînement), RF, XGBoost. GroupKFold à cinq plis par patient sur DS1 ; imputation, standardisation, sélection et équilibrage dans l'entraînement. Les transformations du signal par enregistrement complet sont hors ligne. Test DS2 historique et strict (sans 202, même patient que 201). DS2 a déjà été consulté : aucune revendication de validation prospective indépendante.",
    "## 2. Audit de la représentation",
    "Voir [audit complet](AUDIT_FEATURES.md) et [fiches scientifiques](FICHES_SCIENTIFIQUES.md). La liste des candidats est définie avant les résultats ; l'audit global descriptif ne sert pas à ajuster un sélecteur sur les plis de validation.",
    f"Le calcul DS1 détecte {int(d.quasi_constant.sum()) if not d.empty else '—'} variable(s) quasi constante(s) (valeur dominante ≥ 99 %), {len(corr)} paires avec |r de Pearson| ≥ 0,90. Les ratios de bandes ont des dépendances algébriques, pas seulement des corrélations.",
    doc_table(corr.head(10),["feature_a","feature_b","pearson"]),
    "Variables dont la médiane varie le plus entre patients relativement à leur IQR global :",
    doc_table(d.sort_values("patient_iqr_over_global_iqr",ascending=False).head(6) if not d.empty else d,["feature","patient_iqr_over_global_iqr","missing_fraction"]),
    "Les médianes et IQR explorent la variabilité interpatient sans distinguer définitivement effet patient et composition en classes. Le tableau des distributions par N/S/V/F et la matrice entière figurent dans outputs/revision/p1.",
    "## 3. Choix P1 sur DS1",
    "Garde-fous fixés avant test : F1 moyen et précision/recall S,V,F à moins de 0,05 de la référence. Les candidats à moins de 0,01 du meilleur F1 moyen admissible sont départagés par dispersion puis dimension.",
    doc_table(c,["config","dimension","f1_mean_folds","f1_std_folds","f1","precision","recall_S","recall_V","recall_F"]),
    f"Choix P1 gelé : **{p1['name']} ({len(p1['features'])} variables)**." if p1 else "Choix P1 non encore gelé.",
    alt_text,
    "## 4. Cinq modèles et stabilité",
    doc_table(m,["model","f1_mean_folds","f1_std_folds","f1_min_folds","f1_max_folds","f1","precision","recall","recall_S","recall_V","recall_F","train_time_s"]),
    "Comparaison historique (ancienne exécution Windows) et recalcul Linux sur features complètes : F1 OOF et dispersion des F1 par pli. Les différences d'environnement et de versions doivent être prises en compte ; une légère variation n'établit pas de supériorité.",
    doc_table(old[["model","f1","f1_std_folds"]].merge(m[["model","f1","f1_std_folds"]],on="model",suffixes=("_avant","_recalcul")) if not old.empty and not m.empty else pd.DataFrame(),["model","f1_avant","f1_recalcul","f1_std_folds_avant","f1_std_folds_recalcul"]),
    "Exemple XGBoost (les CSV détaillent chaque modèle et patient) :",
    doc_table(folds[folds.model=="xgb"] if not folds.empty else folds,["fold","patients","n_N","n_S","n_V","n_F","f1","recall","recall_S","recall_V","recall_F"]),
    stability_text+" La composition en classes et les patients atypiques sont des explications possibles, pas des preuves causales. Le F1 agrégé est différent de la moyenne non pondérée des plis. Les scores par patient sans anomalie ne renseignent pas sur le rappel/F1 positifs. Des comparaisons appariées par patient (bootstrap exploratoire par groupe) peuvent quantifier l'incertitude ; cinq plis et 22 patients limitent les inférences, notamment pour F. Aucun patient n'est supprimé pour améliorer la dispersion.",
    "## 5. Ablation et sensibilité",
    "Même partition par patient, sauf comparaison explicite StratifiedGroupKFold. Les familles isolées représentent un autre type d'intervention. Les blocs indispensables (lecture, classification, évaluation) ne sont pas retirés. Logreg et XGB servent de sondes linéaire/non linéaire, les cinq modèles sont réservés aux configurations finales. Les essais achevés sont listés ci-dessous ; les expériences absentes doivent être calculées.",
    doc_table(b,["config","type","model","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"]),
    block_text,
    "## 6. Prototype 2",
    "ACP descriptive : covariance de variables standardisées, vecteurs propres et variance cumulée ; la projection prédictive est refaite sur chaque pli. Voir les CSV variance/loadings/covariance et contributions (coefficients des vecteurs propres au carré). La recherche automatique compare cinq dimensions au plus, adaptées au nombre de features : le choix est optimal relativement à cette grille et ces critères, pas une preuve globale. ANOVA, MI, RFE et importance RF sont supervisées ; la sélection physiologique est fixée avant labels.",
    doc_table(s,["config","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"]),
    "Choix gelés : "+", ".join(f"{k} : {v['method'] or 'variables originales'}, k={v['k']}, admissibilité={v.get('admissible','comparaison')}" for k,v in p2["configs"].items()) if p2 else "Recherche P2 en cours : aucun choix définitif annoncé.",
    f"Configurations historiques réévaluées sur DS1 : PCA 25, F1 moyen {measure(s,'pca_25','logreg','f1_mean_folds')}, rappel S {measure(s,'pca_25','logreg','recall_S')}; RF 3, F1 moyen {measure(s,'rf_3','logreg','f1_mean_folds')}, rappel F {measure(s,'rf_3','logreg','recall_F')}. Ces valeurs doivent être comparées aux garde-fous de la référence, non aux anciens résultats DS2.",
    "La dimension initiale est la référence de comparaison. Une réduction d'une seule variable ou composante n'est qu'un gain dimensionnel marginal ; il faut interpréter les performances et le coût plutôt que revendiquer une forte compression.",
    doc_table(m2,["config","model","dimension","f1_mean_folds","f1_std_folds","precision","recall","specificity","balanced_acc","roc_auc","recall_S","recall_V","recall_F","train_time_s"]),
    "## 7. Test final",
    "Les configurations proviennent uniquement de choix DS1 figés. DS2 strict exclut 202. Les nouvelles métriques sont ci-dessous lorsqu'elles sont disponibles ; les scores historiques de DS2 ne sont pas utilisés pour adapter les choix.",
    doc_table(f,["config","split","model","dimension","f1","precision","recall","specificity","balanced_acc","roc_auc","recall_S","recall_V","recall_F","train_time_s"]),
    "Avant/après P1 sur DS2 historique (ancienne exécution Windows, nouvelle exécution Linux, configuration complète) :",
    doc_table(read("historique/p1_ds2_avant.csv")[["model","f1","recall_S"]].merge(f[(f.config=="complet")&(f.split=="DS2 historique")][["model","f1","recall_S"]],on="model",suffixes=("_avant","_recalcul")) if not f.empty else pd.DataFrame(),["model","f1_avant","f1_recalcul","recall_S_avant","recall_S_recalcul"]),
    "## 8. Changements et limites",
    "| Fichiers | Avant | Maintenant |\n|---|---|---|\n| src/models.py, main.py | six modèles, référence non apprenante | cinq modèles supervisés, logreg, DS2 opt-in |\n| src/evaluate.py | F1 global et écart-type | métriques par pli/patient, groupes constants, sélection par pli |\n| src/feature_audit.py, revision.py | choix de familles et dimensions anciens | candidats, audit, phases DS1/DS2 séparées, signature du jeu |\n| prototype1/étapes 7–8, prototype2/étapes 9–10 | conclusions dépendantes d'exécutions anciennes | lecture des CSV de la révision sans scores codés en dur |\n| docs et outputs | rapports et résultats anciens | documentation révisée, anciens scores identifiés, nouveaux calculs disponibles |",
    "Les tolérances multicritères sont des propositions méthodologiques à valider avec l'encadrant. Les nouveaux chiffres résultent de versions Linux indiquées dans environnement.json et peuvent varier sur d'autres machines. Les calculs de features en millivolts et la normalisation globale sont conservés. Le prototype 3 est préparé scientifiquement et ne prétend pas être implémenté. Les expériences manquantes, si présentes, sont à relancer avec revision.py. Voir [questions pour l'oral](QUESTIONS_ORAL.md)."]
    Path("docs/REVISION_P1_P2.md").write_text("\n\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__":main()
