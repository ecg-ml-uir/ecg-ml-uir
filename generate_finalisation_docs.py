"""Compléments PDF reproductibles à partir des CSV de finalisation."""
import argparse
from pathlib import Path
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from pypdf import PdfReader, PdfWriter

ROOT=Path("outputs/finalisation"); DOC=Path("docs")
ext=pd.read_csv(ROOT/"incart/resume.csv").iloc[0]
ci=pd.read_csv(ROOT/"incart/bootstrap_patients.csv").iloc[0]
internal=pd.read_csv(ROOT/"xgb_detectes.csv")
sens=pd.read_csv(ROOT/"pseudo_sensibilite_resume.csv")
fmt=lambda x:f"{x:.3f}".replace(".",",")
pct=lambda x:f"{100*x:.1f} %".replace(".",",")
NAVY=HexColor("#17233D"); RED=HexColor("#C83D53"); MUTED=HexColor("#CAD3E5"); LIGHT=HexColor("#F2F5FA")

def report():
    path=DOC/"Rapport_Finalisation_ECG.pdf"
    style=getSampleStyleSheet()
    style.add(ParagraphStyle(name="Body",fontName="Helvetica",fontSize=10.5,leading=15,textColor=NAVY,spaceAfter=9))
    style.add(ParagraphStyle(name="Head",fontName="Helvetica-Bold",fontSize=15,leading=19,textColor=NAVY,spaceBefore=12,spaceAfter=7))
    style.add(ParagraphStyle(name="Big",fontName="Helvetica-Bold",fontSize=25,leading=29,textColor=NAVY,spaceAfter=10))
    style.add(ParagraphStyle(name="Small",fontName="Helvetica",fontSize=8.5,leading=12,textColor=HexColor("#506079"),spaceAfter=8))
    p=lambda t:Paragraph(t,style["Body"])
    h=lambda t:Paragraph(t,style["Head"])
    def table(values,widths):
        t=Table(values,colWidths=widths,hAlign="LEFT",repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),white),
                               ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
                               ("FONTSIZE",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),7),
                               ("BOTTOMPADDING",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[LIGHT,white]),
                               ("LINEBELOW",(0,0),(-1,0),1,RED),("ALIGN",(1,1),(-1,-1),"RIGHT")]))
        return t
    total=internal[internal.protocole.eq("événements DS2 strict")].iloc[0]
    matched=internal[internal.protocole.eq("test DS2 strict (sans 202)")].iloc[0]
    values=[["Protocole","F1","Précision","Rappel"],
            ["DS2 strict, appariés",fmt(matched.f1),fmt(matched.precision),fmt(matched.recall)],
            ["DS2 strict, événements",fmt(total.f1),fmt(total.precision),fmt(total.recall)],
            ["INCART, événements",fmt(ext.f1),fmt(ext.precision),fmt(ext.recall)]]
    story=[Paragraph("Université Internationale de Rabat · ECG ML · 22 décembre 2026",style["Small"]),
           Paragraph("Finalisation du projet ECG ML",style["Big"]),
           p("Complément au rapport historique : validation externe, évaluation complète et robustesse par patient."),
           h("1. Protocole figé avant INCART"),
           p("XGBoost avec 37 caractéristiques, pics NeuroKit2, labels experts et apprentissage uniquement sur MIT-BIH DS1. La dérivation II d'INCART est rééchantillonnée de 257 à 360 Hz. Les 75 ECG (32 patients) sont évalués sans réentraînement ni adaptation du seuil."),
           h("2. Résultats événementiels"),table(values,[226,72,78,72]),Spacer(1,8),
           p(f"INCART : {int(ext.n_ref)} références N/S/V/F ; {int(ext.tp)} vrais positifs, {int(ext.fp)} faux positifs et {int(ext.fn)} faux négatifs. Sensibilité de détection {pct(ext.detection_se)}, précision des pics {pct(ext.detection_ppv)}."),
           p(f"Rappels INCART par type : S {pct(ext.recall_S)}, V {pct(ext.recall_V)}, F {pct(ext.recall_F)}. Le F1 est de {fmt(ext.f1)}, avec IC 95 % [{fmt(ci.f1_ci95_low)} ; {fmt(ci.f1_ci95_high)}] par bootstrap de 32 patients (2 000 tirages)."),
           p("Les anomalies manquées par le détecteur deviennent des faux négatifs. Toute alerte non appariée est comptée en faux positif. Les Q sont ignorés. Une mesure limitée aux battements appariés surestime potentiellement les performances de bout en bout."),
           p("Les différences de cohortes et de distribution des anomalies interdisent d'attribuer l'écart entre DS2 et INCART à une amélioration intrinsèque du modèle."),
           PageBreak(),
           h("3. Sensibilité des pseudo-labels sur DS1"),
           p("Régression logistique sur pseudo-labels DBSCAN, cinq plis groupés par patient, grille figée avant calcul. Valeurs : F1 anormal moyen des plis."),
           table([["Facteur eps","5 %","10 %","15 %","20 %","25 %"]]+[
             [str(f).replace(".",",")]+[fmt(sens[(sens.eps_factor==f)&(sens.dominant_share==s)].f1_mean.iloc[0])
             for s in [.05,.10,.15,.20,.25]] for f in [.8,1.,1.2]],[98,70,70,70,70,70]),Spacer(1,8),
           p("Le maximum exploratoire est 0,455 (eps ×1, seuil 25 %), avec dispersion 0,246. Le défaut historique 15 % reste disponible et n'est pas remplacé en fonction du test externe. Une anomalie fréquente chez un patient peut rester dans un groupe dominant."),
           h("4. Pipeline et reproductibilité"),
           p("Le point d'entrée unique main.py permet d'entraîner, sauvegarder, prédire sans fichier .atr et tester sur une base externe. Les paramètres de prétraitement, le choix de variables, la réduction, les ensembles, le seuil OOF et le cache sont propagés. Un ECG réel sans fichier d'annotations a été traité avec succès : 2 270 battements classés."),
           p("Le notebook pipeline_complet.ipynb et les CSV documentent les expériences ; download_data.py récupère les deux bases publiques. Les modèles restent locaux et l'interface Streamlit est un démonstrateur pédagogique."),
           h("5. Limites et conclusion"),
           p("Le traitement utilise des informations futures à l'échelle de l'enregistrement (RR suivant, normalisation, filtrage aller-retour). Il reste hors ligne. La classe N est une catégorie AAMI, et le système n'est pas destiné au diagnostic clinique. La réduction 37 à 36 variables est modeste ; la PCA n'améliore pas systématiquement DS1."),
           p("DS2 a été consulté historiquement. La nouvelle validation INCART est indépendante de l'apprentissage ; elle ne doit pas servir à choisir les paramètres post hoc."),
           Paragraph("Sources : PhysioNet MIT-BIH 1.0.0 et INCART 1.0.0 ; résultats outputs/finalisation/ (CSV), protocole détaillé docs/FINALISATION.md.",style["Small"])]
    def footer(c,d):
        c.setStrokeColor(RED);c.line(50,44,545,44)
        c.setFillColor(NAVY);c.setFont("Helvetica",9);c.drawString(50,29,"ECG ML · Complément de finalisation")
        c.drawRightString(545,29,str(d.page))
    SimpleDocTemplate(str(path),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=48,bottomMargin=60).build(story,onFirstPage=footer,onLaterPages=footer)
    return path


def slides():
    path=DOC/"Presentation_Finalisation_ECG.pdf"
    W,H=1440,810
    c=canvas.Canvas(str(path),pagesize=(W,H))
    def text(x,y,t,size=25,bold=False,color=white):
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size);c.setFillColor(color);c.drawString(x,y,t)
    def begin(kicker,title,subtitle,source):
        c.setFillColor(NAVY);c.rect(0,0,W,H,stroke=0,fill=1)
        text(96,702,kicker,19,True,HexColor("#FDA9B8"))
        text(96,626,title,44,True)
        text(96,565,subtitle,25,False,MUTED)
        text(96,45,source,15,False,MUTED)
    def bar(x,y,label,val,color=RED):
        text(x,y+22,label,25,True);c.setFillColor(HexColor("#293A59"));c.rect(x,y-25,730,20,fill=1,stroke=0)
        c.setFillColor(color);c.rect(x,y-25,730*val,20,fill=1,stroke=0);text(x+750,y-24,fmt(val),26,True)
    begin("VALIDATION EXTERNE","Validation INCART sans réentraînement","75 ECG, 32 patients ; dérivation II, 257 Hz rééchantillonnés à 360 Hz",
          "Source : PhysioNet INCART v1.0.0 ; outputs/finalisation/incart/resume.csv et bootstrap_patients.csv")
    for x,n,lab in [(96,fmt(ext.f1),"F1 événementiel"),(530,pct(ext.precision),"Précision"),(964,pct(ext.recall),"Rappel")]:
        text(x,402,n,74,True,HexColor("#FF7F94"));text(x,346,lab,28,True)
    text(96,245,f"IC 95 % du F1 : [{fmt(ci.f1_ci95_low)} ; {fmt(ci.f1_ci95_high)}] (bootstrap patient)",29)
    text(96,177,"XGBoost, 37 variables, pics NeuroKit2, entraînement uniquement sur MIT-BIH DS1",25,False,MUTED)
    c.showPage()
    begin("ÉVALUATION COMPLÈTE","Les erreurs du détecteur comptent aussi","Même modèle XGBoost ; DS2 strict, sans l'enregistrement 202",
          "Source : outputs/finalisation/xgb_detectes.csv. F1 de la classe anormale.")
    bar(96,452,"Battements appariés",float(internal.loc[internal.protocole.eq("test DS2 strict (sans 202)"),"f1"].iloc[0]),HexColor("#80C2CD"))
    bar(96,317,"Évaluation événementielle",float(internal.loc[internal.protocole.eq("événements DS2 strict"),"f1"].iloc[0]))
    text(96,181,"46 anomalies manquées avant classification ; 244 alertes non appariées sur DS2 strict.",25)
    text(96,130,"Une alerte non appariée est un faux positif ; une anomalie manquée est un faux négatif.",22,False,MUTED)
    c.showPage()
    begin("PSEUDO-LABELS","Le seuil de fréquence des groupes reste heuristique","F1 moyen sur 5 plis DS1 par patient, régression logistique sur pseudo-labels DBSCAN",
          "Source : outputs/finalisation/pseudo_sensibilite_resume.csv ; aucune sélection sur INCART.")
    headers=["Facteur eps","5 %","10 %","15 %","20 %","25 %"]
    xs=[96,340,530,720,910,1100]
    for x,l in zip(xs,headers):text(x,468,l,25,True)
    for iy,f in enumerate([.8,1.,1.2]):
        y=394-iy*75
        c.setFillColor(HexColor("#24344F"));c.rect(88,y-15,1258,58,stroke=0,fill=1)
        text(xs[0],y,str(f).replace(".",","),24)
        for j,s in enumerate([.05,.10,.15,.20,.25]):
            v=sens[(sens.eps_factor==f)&(sens.dominant_share==s)].f1_mean.iloc[0]
            text(xs[j+1],y,fmt(v),24,True if f==1 and s==.25 else False,HexColor("#FF8DA1") if f==1 and s==.25 else white)
    text(96,143,"Le meilleur F1 exploratoire (0,455) varie fortement selon les plis (écart-type 0,246).",25)
    text(96,100,"Le seuil historique de 15 % reste le défaut ; l'atypicité locale ne suffit pas à identifier une anomalie.",21,False,MUTED)
    c.showPage()
    begin("CONCLUSION ACTUALISÉE","Une chaîne hors ligne complète","Un seul programme, du signal ECG brut à une prédiction exportable",
          "Sources : main.py, src/inference.py, app.py, docs/FINALISATION.md")
    for y,head,body in [(448,"Entrée","ECG non annoté (.hea/.dat ou CSV en mV)"),(344,"Traitement","Filtrage, pics R, 37 variables, modèle figé"),(240,"Sortie","Prédiction binaire N ou S/V/F, scores, CSV et visualisation")]:
        text(96,y,head,28,True,HexColor("#FF8DA1"));text(325,y,body,27)
    text(96,125,"Limite : le traitement n'est pas causal et le démonstrateur n'a pas d'usage diagnostique.",24,False,MUTED)
    c.showPage();c.save()
    return path

def assemble(source, supplement, target):
    writer=PdfWriter()
    writer.append(PdfReader(source));writer.append(PdfReader(supplement))
    with open(target,"wb") as f:writer.write(f)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--assemble",action="store_true",help="assembler en plus les PDF historiques et les compléments")
    a=p.parse_args()
    r,s=report(),slides()
    if a.assemble:
        assemble(DOC/"Rapport_Projet_ECG.pdf",r,DOC/"Rapport_Projet_ECG_final.pdf")
        assemble(DOC/"Presentation_Projet_ECG.pdf",s,DOC/"Presentation_Projet_ECG_final.pdf")
