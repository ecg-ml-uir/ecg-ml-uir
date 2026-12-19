"""Export PDF du support oral Markdown (les données et la source restent éditables)."""
from pathlib import Path
from xml.sax.saxutils import escape
import re
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph,Table,TableStyle,Image,Spacer,KeepInFrame
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

W,H=960,540
font="Helvetica";bold="Helvetica-Bold"
for base in [Path("/usr/share/fonts/truetype/dejavu"),Path("C:/Windows/Fonts")]:
    a,b=(base/"DejaVuSans.ttf",base/"DejaVuSans-Bold.ttf") if (base/"DejaVuSans.ttf").exists() else (base/"arial.ttf",base/"arialbd.ttf")
    if a.exists() and b.exists():
        pdfmetrics.registerFont(TTFont("Slides",str(a)));pdfmetrics.registerFont(TTFont("SlidesBold",str(b)))
        pdfmetrics.registerFontFamily("Slides",normal="Slides",bold="SlidesBold")
        font,bold="Slides","SlidesBold";break
NAVY=colors.HexColor("#123F55");INK=colors.HexColor("#273347");TEAL=colors.HexColor("#176980")
def paragraph(s,size=20,weight=False,color=INK,leading=None):
    s=escape(s.replace("−","-").replace("≠","différent de"))
    s=re.sub(r"\*\*(.*?)\*\*",r"<b>\1</b>",s)
    return Paragraph(s,ParagraphStyle("p",fontName=bold if weight else font,fontSize=size,leading=leading or size*1.25,textColor=color,spaceAfter=8))
def table(lines,width=850):
    rows=[[v.strip() for v in line.strip().strip("|").split("|")] for line in lines if not re.fullmatch(r"[| :\-]+",line.strip())]
    if not rows:return Spacer(1,3)
    n=len(rows[0]);weights=[1.65]+[1]*(n-1)
    data=[[paragraph(x,15.5,r==0,colors.white if r==0 else INK,19) for x in row] for r,row in enumerate(rows)]
    t=Table(data,colWidths=[width*w/sum(weights) for w in weights],repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EAF2F5")]),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
    return t
def content(lines,src):
    out=[];i=0
    while i<len(lines):
        v=lines[i].strip()
        if not v:i+=1;continue
        if v.startswith("|"):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith("|"):rows.append(lines[i]);i+=1
            out.append(table(rows));out.append(Spacer(1,14));continue
        if v.startswith("!["):
            m=re.match(r"!?\[.*?\]\((.*?)\)",v)
            p=(src.parent/m.group(1)).resolve() if m else None
            if p and p.exists():
                im=Image(str(p));ratio=min(800/im.imageWidth,310/im.imageHeight);im.drawWidth=im.imageWidth*ratio;im.drawHeight=im.imageHeight*ratio
                out.append(im);out.append(Spacer(1,9))
        elif v.startswith("## "):out.append(paragraph(v[3:],24,True,TEAL));out.append(Spacer(1,10))
        elif v.startswith("- "):out.append(paragraph("•  "+v[2:],19));out.append(Spacer(1,8))
        else:out.append(paragraph(v,18));out.append(Spacer(1,8))
        i+=1
    return out
def convert(src):
    src=Path(src).resolve();parts=src.read_text(encoding="utf-8").split("\n---\n")
    if parts[0].startswith("---\nmarp:"):parts=parts[1:]
    path=src.with_name(src.stem+"_revision.pdf")
    c=canvas.Canvas(str(path),pagesize=(W,H),pageCompression=1)
    for i,part in enumerate(parts,1):
        lines=part.strip().splitlines()
        heading=lines.pop(0).removeprefix("# ")
        c.setFillColor(colors.white);c.rect(0,0,W,H,fill=1,stroke=0)
        c.setFillColor(TEAL);c.rect(0,H-9,W,9,fill=1,stroke=0)
        start=74 if i==1 else 34
        title=paragraph(heading,36 if i==1 else 31,True,NAVY,40)
        _,th=title.wrapOn(c,850,70);title.drawOn(c,55,H-start-th)
        top=H-start-th-18
        flow=content(lines,src)
        # KeepInFrame scales the entire body only when needed; slide margins remain fixed.
        frame=KeepInFrame(850,top-45,flow,hAlign="LEFT",vAlign="TOP",mode="shrink")
        fw,fh=frame.wrapOn(c,850,top-45);frame.drawOn(c,55,top-fh)
        c.setStrokeColor(colors.HexColor("#CCDBE0"));c.line(55,34,W-55,34)
        c.setFillColor(colors.HexColor("#517080"));c.setFont(font,10);c.drawString(55,19,"UIR | ECG Beat Classification");c.drawRightString(W-55,19,f"{i}/{len(parts)}")
        c.showPage()
    c.save()
    print(path)
if __name__=="__main__":
    for f in ["prototype1/docs/PRESENTATION_P1.md","prototype2/docs/PRESENTATION_P2.md"]:convert(f)
