"""Rapports PDF synthétiques à partir des seuls calculs disponibles (pip install reportlab)."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

P=Path("outputs/revision")
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="Body",fontName="Helvetica",fontSize=10.5,leading=15,textColor=colors.HexColor("#273347"),spaceAfter=8))
styles.add(ParagraphStyle(name="Section",fontName="Helvetica-Bold",fontSize=20,leading=24,textColor=colors.HexColor("#113B53"),spaceAfter=14))
styles.add(ParagraphStyle(name="SmallTable",fontName="Helvetica",fontSize=9,leading=11,textColor=colors.HexColor("#273347")))
styles.add(ParagraphStyle(name="WhiteTable",parent=styles["SmallTable"],fontName="Helvetica-Bold",textColor=colors.white))
styles.add(ParagraphStyle(name="SubtitleInfo",fontName="Helvetica",fontSize=12,leading=17,textColor=colors.HexColor("#336478"),spaceAfter=10))
def read(f):
    q=P/f
    return pd.read_csv(q) if q.exists() else pd.DataFrame()
def choice(f):
    q=P/f
    return json.loads(q.read_text(encoding="utf-8")) if q.exists() else None
def para(txt,style="Body"):
    return Paragraph(escape(str(txt).replace("−","-").replace("—","-").replace("→"," > ").replace("≥",">=").replace("≤","<=")),styles[style])
def tab(df,fields,labels=None,widths=None):
    if df.empty:return para("Calcul non encore disponible. Les prochaines exécutions complètent ce tableau.")
    fields=[c for c in fields if c in df]
    labs=labels or fields
    def val(x):return "n/d" if pd.isna(x) else f"{x:.3f}" if isinstance(x,float) else str(x)
    body=[[para(l,"WhiteTable") for l in labs]]+[[para(val(x),"SmallTable") for x in row] for row in df[fields].itertuples(index=False,name=None)]
    w=746/sum(widths) if widths else 746/len(fields)
    t=Table(body,colWidths=[x*w for x in widths] if widths else [w]*len(fields),repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#16465D")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EFF4F6")]),("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),3),("TOPPADDING",(0,0),(-1,-1),3),("LINEBELOW",(0,-1),(-1,-1),0.5,colors.HexColor("#B5C9D1"))]))
    return t
def img(f,width=600,height=350):
    p=P/f
    if not p.exists():return para("Figure non encore disponible.")
    i=Image(str(p));scale=min(width/i.imageWidth,height/i.imageHeight);i.drawWidth=i.imageWidth*scale;i.drawHeight=i.imageHeight*scale;i.hAlign="LEFT";return i
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor("#B5C9D1"));canvas.line(48,35,794,35)
    canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#526777"));canvas.drawString(48,21,"UIR | ECG Beat Classification | Révision P1/P2 | Résultats recalculés")
    canvas.drawRightString(794,21,str(doc.page))
def save(path,story):
    doc=SimpleDocTemplate(path,pagesize=landscape(A4),leftMargin=48,rightMargin=48,topMargin=35,bottomMargin=45)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
def header(title,sub):
    return [para(title,"Section"),para(sub,"SubtitleInfo")]
def main():
    c=read("p1/comparaison_candidats.csv");m=read("p1/comparaison_modeles.csv");b=read("blocs/comparaison.csv");folds=read("p1/retenu_cinq_folds.csv")
    p1=choice("p1/choix.json");p2=choice("p2/choix.json");s=read("p2/recherche_ds1.csv");m2=read("p2/comparaison_modeles.csv");f=read("test_final/metriques.csv")
    title="ECG Beat Classification - Prototype 1 révisé"
    story=header(title,"Pr. Alaa Zniber | UIR | Big Data & IA, 4e année")
    story += [para("Groupe : Mohammed El Ghali Cherkaoui Meknassi, Nada Ezzouine, Amine Fellah et Anas Chentouf."),
    para("Objectif : classification normale/anormale sur MIT-BIH Arrhythmia. 44 enregistrements, DS1 pour apprentissage/validation groupée et DS2 pour le test historique. Test strict sans 202 (même patient que 201). DS2 a déjà été consulté dans la version précédente."),
    para("La référence est désormais la régression logistique, accompagnée de KNN, SVM à noyau RBF, Random Forest et XGBoost. Imputation, standardisation, sélection et équilibrage sont ajustés dans les plis d'entraînement."),
    para("Signal : ligne de base par médianes 200/600 ms ; Butterworth 0,5-40 Hz sans déphasage ; normalisation par enregistrement ; fenêtre asymétrique -0,25/+0,45 s au pic R. Le protocole est hors ligne."),
    para("Représentation : 37 variables de rythme RR, morphologie QRS, statistiques, Welch, DWT, STFT et CWT. Audit détaillé dans docs/AUDIT_FEATURES.md ; fiches mathématiques dans docs/FICHES_SCIENTIFIQUES.md."),
    para("Les chiffres de ce rapport proviennent exclusivement des fichiers de résultats de la révision. Les anciennes sorties Windows sont conservées à part et ne guident aucun choix DS2."),PageBreak()]
    story+=header("Audit et sélection de variables","Comparaison des candidats sur DS1 avec régression logistique")
    story+=[tab(c,["config","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"],["Candidat","Dim.","F1 moyen","Écart-type","Précision","R S","R V","R F"],[2.5,0.6,1,1,1,1,1,1]),Spacer(1,10),
           para("Règle : garde-fous de 0,05 sur F1 moyen, précision et rappels par classe ; parmi les F1 moyens à 0,01 du meilleur candidat admissible, priorité à la stabilité puis à la dimension."),
           para("Choix gelé : "+p1["name"]+", "+str(len(p1["features"]))+" variables." if p1 else "Choix non encore gelé."),
           para("Analyser les différences d'écart-type, de précision et de rappel par type avant de retenir une réduction. Les 32 variables sans dépendances constituent une hypothèse argumentée ; RR relatifs + QRS teste un compromis physiologique. Les propositions ne garantissent pas un gain clinique."),img("p1/candidats_f1.png",400,145),PageBreak()]
    story+=header("Modèles et stabilité","Moyenne par pli, dispersion et performance OOF")
    story+=[tab(m,["model","f1_mean_folds","f1_std_folds","f1","precision","recall","recall_S","recall_V","recall_F"],["Modèle","F1 moyen","Écart-type","F1 OOF","Précision","Recall","R S","R V","R F"]),Spacer(1,10),
           para("XGBoost par pli : la composition en classes varie fortement entre groupes de patients."),
           tab(folds[folds.model=="xgb"] if not folds.empty else folds,["fold","patients","n_N","n_S","n_V","n_F","f1","recall"],["Pli","Patients","N","S","V","F","F1","Recall"],[.5,2,1,1,1,1,1,1]),
           Spacer(1,10),para("L'écart-type n'est pas un test de significativité. Les plis difficiles peuvent refléter la composition en classes, le faible nombre de patients ou les cas atypiques. Aucun patient n'est retiré pour réduire la dispersion."),PageBreak()]
    story+=header("Contribution des blocs","Ablations et sensibilité sur DS1, mêmes patients par pli")
    story += [para("Examiner le tableau complet dans outputs/revision/blocs/comparaison.csv. Les résultats absents correspondent aux expériences non terminées."),
              tab(b[b.model=="logreg"].iloc[:15] if not b.empty else b,["config","type","f1_mean_folds","f1_std_folds","recall_S","recall_V","recall_F"],["Configuration","Type","F1 moyen","Écart-type","R S","R V","R F"],[1.8,1.6,1,1,1,1,1]),PageBreak()]
    if not b.empty and len(b[b.model=="logreg"])>15:
        story+=header("Contribution des blocs (suite)","Sensibilité aux paramètres du signal et de l'équilibre")
        story += [tab(b[b.model=="logreg"].iloc[15:],["config","type","f1_mean_folds","f1_std_folds","recall_S","recall_V","recall_F"],["Configuration","Type","F1 moyen","Écart-type","R S","R V","R F"],[1.8,1.6,1,1,1,1,1]),para("La comparaison XGBoost complète est disponible dans le CSV et le rapport Markdown."),PageBreak()]
    story+=header("Évaluation finale et limites","DS2 uniquement après gel des choix")
    story+=[tab(f[f.config.isin(["complet","p1_reference"])] if not f.empty else f,["split","model","f1","precision","recall","specificity","recall_S","recall_V","recall_F"],["Test","Modèle","F1","Précision","Recall","Spéc.","R S","R V","R F"],[1.5,1,1,1,1,1,1,1,1]),
            para("Limites : données historiques déjà consultées, variabilité interpatient, petite classe F, traitements utilisant des informations futures. Vérifier les chiffres et le compromis fonctionnel avant nouvelle validation externe. Les paramètres et résultats détaillés sont dans le dépôt.")]
    save("prototype1/docs/Rapport_Prototype1_revision.pdf",story)
    story=header("ECG Beat Classification - Prototype 2 révisé","Réduction de dimension et sélection de variables | UIR")
    story += [para("La dimension initiale provient du choix P1 : "+str(len(p1["features"]))+" variables." if p1 else "Le choix P1 doit précéder l'étude P2."),
              para("ACP : centrer et réduire, former la covariance, calculer les vecteurs propres, projeter sur k composantes. L'ACP est non supervisée ; une faible variance peut porter une information discriminante. La transformation est ajustée dans chaque pli."),
              img("p2/variance.png",480,310),para("Variance descriptive sur DS1 seulement. Les composantes, valeurs propres et contributions sont enregistrées dans outputs/revision/p2/."),
              PageBreak()]
    story+=header("Recherche de dimension et méthode","PCA, ANOVA, information mutuelle, RFE, forêt aléatoire et physiologie")
    story+=[para("La règle multicritère est identique à P1 : conserver précision et rappels par type, maximiser le F1 moyen et privilégier la stabilité. Une réduction non admissible est une comparaison exploratoire."),
            tab(s.iloc[:15],["config","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"],["Configuration","Dim.","F1 moyen","Écart-type","Précision","R S","R V","R F"],[1.7,.7,1,1,1,1,1,1]),PageBreak()]
    if len(s)>15:
        story+=header("Recherche de dimension (suite)","Méthodes de sélection et candidat physiologique")
        story += [tab(s.iloc[15:],["config","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"],["Configuration","Dim.","F1 moyen","Écart-type","Précision","R S","R V","R F"],[1.7,.7,1,1,1,1,1,1]),PageBreak()]
    story+=header("Comparaison des cinq modèles","Configurations retenues sur DS1")
    story += [para(", ".join(f"{k}: {v['method'] or 'originales'}, {v['k']}" for k,v in p2["configs"].items()) if p2 else "Recherche inachevée : aucun choix de k définitif annoncé."),
              tab(m2,["config","model","dimension","f1_mean_folds","f1_std_folds","precision","recall_S","recall_V","recall_F"],["Configuration","Modèle","Dim.","F1 moyen","Écart-type","Précision","R S","R V","R F"],[1.4,1,.6,1,1,1,1,1,1]),
              para("Comparer stabilité des fréquences de sélection par pli, interprétabilité et coût. Les fiches scientifiques précisent les algorithmes et paramètres."),PageBreak()]
    story+=header("Test final et discussion","DS2 historique et DS2 strict")
    story += [tab(f[f.split=="DS2 historique"] if not f.empty else f,["config","split","model","f1","precision","recall","recall_S","recall_V","recall_F"],["Configuration","Test","Modèle","F1","Précision","Recall","R S","R V","R F"],[1.3,1.4,.8,1,1,1,1,1,1]),
              para("Aucune configuration n'est changée après DS2. La nouvelle analyse reste rétrospective : les anciens prototypes ont déjà consulté DS2. Une validation externe serait nécessaire pour des revendications prospectives.")]
    if not f.empty:
        story += [PageBreak()]+header("Test strict","Patients de DS2 absents de DS1")
        story += [tab(f[f.split=="DS2 strict"],["config","split","model","f1","precision","recall","recall_S","recall_V","recall_F"],["Configuration","Test","Modèle","F1","Précision","Recall","R S","R V","R F"],[1.3,1.4,.8,1,1,1,1,1,1])]
    save("prototype2/docs/Rapport_Prototype2_revision.pdf",story)
if __name__=="__main__":main()
