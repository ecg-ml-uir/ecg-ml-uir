"""Sources Markdown de support oral, exportables avec Marp (graphiques locaux)."""
from pathlib import Path
import json
import pandas as pd
P=Path("outputs/revision")
def read(f):
    p=P/f
    return pd.read_csv(p) if p.exists() else pd.DataFrame()
def choice(f):
    p=P/f
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
def table(t,cols,labels):
    if t.empty:return "Calcul non encore disponible."
    def f(v):return "—" if pd.isna(v) else f"{v:.3f}" if isinstance(v,float) else str(v)
    return "\n".join(["| "+" | ".join(labels)+" |","| "+" | ".join(["---"]*len(cols))+" |"]+["| "+" | ".join(f(v) for v in row)+" |" for row in t[cols].itertuples(index=False,name=None)])
def image(f,w=750):
    return f"![w:{w}](../../outputs/revision/{f})" if (P/f).exists() else "Figure non encore disponible."
def write(path,slides):
    Path(path).write_text("---\nmarp: true\ntheme: default\npaginate: true\nsize: 16:9\n---\n\n"+"\n\n---\n\n".join(slides)+"\n",encoding="utf-8")
def main():
    c=read("p1/comparaison_candidats.csv");m=read("p1/comparaison_modeles.csv");b=read("blocs/comparaison.csv")
    s=read("p2/recherche_ds1.csv");q=read("p2/comparaison_modeles.csv");f=read("test_final/metriques.csv")
    p1=choice("p1/choix.json");p2=choice("p2/choix.json")
    choice1=f"**Choix DS1 : {p1['name']}, {len(p1['features'])} variables.**" if p1 else "Choix non encore gelé."
    choice2="\n".join(f"- {name} : {v['method'] or 'variables originales'}, {v['k']} dimensions" for name,v in p2["configs"].items()) if p2 else "Choix P2 non encore gelé."
    write("prototype1/docs/PRESENTATION_P1.md",[
        "# ECG Beat Classification\n## Prototype 1 — Révision\nUIR · 4e année Big Data & IA\n\nEncadrant : Pr. Alaa Zniber\n\nMohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah, Anas Chentouf",
        "# Protocole\n- MIT-BIH : 44 enregistrements après exclusion des enregistrements avec pacemaker.\n- DS1 : 50 994 battements, apprentissage et validation groupée en cinq plis.\n- DS2 : 49 685 battements, test seulement après gel des configurations. Test strict sans 202, lié à 201.\n- DS2 a déjà été consulté historiquement.",
        "# Traitement et représentation du signal\n- Médianes 200/600 ms, Butterworth 0,5–40 Hz, phase nulle hors ligne.\n- Recalage ±50 ms et fenêtre asymétrique −250/+450 ms autour de R.\n- RR absolus et relatifs, morphologie QRS, statistiques, Welch, DWT, STFT et CWT.\n- 37 caractéristiques de référence, unités et formules dans l'audit.\n\n![Signal brut, ligne de base et signal filtré (record 208)](../../outputs/etape3_signal_208_MLII_median_bandpass_zscore_0.png)",
        "# Réduction proposée et stabilité\n"+table(c,["config","dimension","f1_mean_folds","f1_std_folds"],["Candidat","Dim.","F1 moyen","Écart-type"])+"\n\n"+choice1+"\n\nLa réduction à 32 est une hypothèse argumentée : le choix est donné par la règle.",
        "# Comparaison des cinq modèles\n"+table(m,["model","f1_mean_folds","f1_std_folds","recall_S","recall_V","recall_F"],["Modèle","F1 moyen","Dispersion","R S","R V","R F"])+"\n\nRégression logistique : baseline supervisée. F1 moyen par pli ≠ F1 OOF.",
        "# Contribution des familles\n"+table(b[(b.model=="logreg") & b.config.isin(["reference","sans_rr","seul_rr","sans_morpho","seul_dwt","seul_cwt"])] if not b.empty else b,["config","f1_mean_folds","recall_S","recall_V","recall_F"],["Config.","F1 moyen","R S","R V","R F"])+"\n\nComparer le rappel S/V/F : l'ablation retire un bloc, la sensibilité modifie ses paramètres.",
        "# Test final et limites\n"+table(f[(f.config=="complet") & (f.split=="DS2 strict")] if not f.empty else f,["model","f1","precision","recall","recall_S"],["Modèle","F1","Précision","Recall","R S"])+"\n\nTest strict, résultats rétrospectifs. Écart-type ≠ significativité. Objectif de validation externe et causalité pour temps réel."
    ])
    pca=s[s.config.str.startswith("pca_") | (s.config=="reference")] if not s.empty else s
    write("prototype2/docs/PRESENTATION_P2.md",[
        "# ECG Beat Classification\n## Prototype 2 — Révision\nPCA et sélection de features\n\nUIR · Pr. Alaa Zniber",
        "# Représentation initiale\n"+choice1+"\n\nLa réduction doit conserver le rythme et la morphologie utiles à la classification.\n\n- Trois ratios d’énergie dans une même famille partagent leur dénominateur : deux déterminent le troisième.\n- Comparer F1 moyen, précision, rappels S/V/F et dispersion.\n- Choix exclusivement sur DS1. Une dimension proche de 37 signifie un gain de compression marginal.",
        "# ACP : variance expliquée\n"+image("p2/variance.png",630)+"\n\nCovariance des variables standardisées, valeurs propres et projection. Une variance élevée ne garantit pas l'information discriminante.",
        "# Choix de k sur DS1\n"+table(pca,["config","dimension","f1_mean_folds","f1_std_folds","recall_S","recall_F"],["Config.","Dim.","F1 moyen","Dispersion","R S","R F"])+"\n\nLe rappel des anomalies rares est un garde-fou, pas seulement le F1.",
        "# Méthodes de sélection\n- ANOVA : séparation des moyennes.\n- MI : dépendance avec la classe.\n- RFE : élimination récursive.\n- RF : réduction d'impureté.\n- Physiologie : intervalles RR relatifs et QRS.\n\nChaque sélecteur est ajusté dans les plis d'apprentissage ; les fréquences de sélection sont enregistrées.",
        "# Configurations figées\n"+choice2+"\n\nLes configurations très petites ne sont pas automatiquement préférées. Si une réduction est inadmissible, la qualifier d'exploratoire.",
        "# Comparaison DS1 : XGBoost et baseline\n"+table(q[q.model.isin(["logreg","xgb"])] if not q.empty else q,["config","model","f1_mean_folds","f1_std_folds","recall_S","recall_F"],["Config.","Modèle","F1 moyen","Disp.","R S","R F"])+"\n\nLes cinq modèles figurent au tableau complet.",
        "# Test final strict\n"+table(f[(f.split=="DS2 strict") & (f.model.isin(["logreg","xgb"]))] if not f.empty else f,["config","model","f1","precision","recall_S","recall_F"],["Config.","Modèle","F1","Préc.","R S","R F"])+"\n\nAucun ajustement après DS2. Conclusions limitées aux patients et au protocole étudiés."
    ])
if __name__=="__main__":main()
