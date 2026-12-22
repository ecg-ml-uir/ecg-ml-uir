"""Démonstrateur pédagogique ECG, hors ligne. Lancer : streamlit run app.py."""
from pathlib import Path
import io
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from src.inference import load_artifact, predict_signal, signal_verdict

st.set_page_config(page_title="ECG ML | UIR", page_icon="♥", layout="wide")
st.title("ECG ML")
st.caption("Projet intégré de Machine Learning · UIR | Analyse de battements hors ligne")
st.info("Démonstrateur de recherche : ce modèle n'est pas un dispositif médical et ses prédictions ne sont pas des diagnostics.")

candidates = [Path("outputs/models/xgb_ds1_clin44.joblib"), Path("outputs/models/xgb_ds1.joblib")]
path = next((p for p in candidates if p.exists()), candidates[-1])
if not path.exists():
    st.error("Entraînez d'abord le modèle local sur DS1.")
    st.code("python main.py --peaks nk_neurokit --model xgb --feature-set clin44 --cv 0 "
            "--save-model outputs/models/xgb_ds1_clin44.joblib")
    st.stop()

@st.cache_resource
def get_model(path, modified):
    return load_artifact(path)

artifact = get_model(str(path), path.stat().st_mtime_ns)
st.sidebar.header("Entrée ECG")
st.sidebar.caption("Modèle : "+artifact["training"]["model"]+" · détecteur : "+artifact["detector"])
upload = st.sidebar.file_uploader("Signal CSV (mV)", type=["csv"])
fs = st.sidebar.number_input("Fréquence d'échantillonnage (Hz)", min_value=80., max_value=2000., value=360., step=1.)
if upload is None:
    st.write("Importez un fichier CSV contenant une colonne numérique de signal MLII ou II en millivolts, sans annotations.")
    st.stop()
try:
    frame = pd.read_csv(io.BytesIO(upload.getvalue()))
except Exception as e:
    st.error(f"CSV illisible : {e}"); st.stop()
if len(frame) > 2_000_000:
    st.error("Fichier trop grand pour ce démonstrateur (2 millions d'échantillons max.)."); st.stop()
col=st.sidebar.selectbox("Colonne ECG",frame.columns)
x=pd.to_numeric(frame[col],errors="coerce").to_numpy(float)
if not len(x) or not np.isfinite(x).all():
    st.error("La colonne doit contenir uniquement des valeurs numériques finies."); st.stop()
if artifact["lead"] != "MLII":
    st.error("Le démonstrateur CSV nécessite un modèle à une dérivation MLII/II."); st.stop()
identity=(hashlib.sha256(upload.getvalue()).hexdigest(),col,fs,len(x))
if st.sidebar.button("Analyser",type="primary"):
    try:
        with st.spinner("Prétraitement, détection et classification…"):
            pred,_=predict_signal(artifact,x,fs)
        st.session_state["ecg_result"]=(*identity,pred)
    except Exception as e:
        st.error(str(e));st.stop()
result=st.session_state.get("ecg_result")
if result is None or result[:4]!=identity: st.stop()
pred=result[4].copy()
normal=int((pred.prediction==0).sum())
abnormal=int((pred.prediction==1).sum())
verdict=signal_verdict(artifact,pred,len(x)/fs)
box={0:st.success,1:st.info,2:st.error}[verdict["level"]]
box(f"**Verdict de l'ECG : {verdict['verdict']}**  \n"
    f"{verdict['abnormal_beats']} battements anormaux sur {verdict['beats']} en {verdict['duration_min']} min "
    f"({verdict['abnormal_per_hour']:.0f} par heure ; seuil d'alerte {verdict['alert_per_hour']:.0f} par heure).")
if len(x)/fs < 600:
    st.caption("Enregistrement court (moins de 10 min) : le taux par heure est peu fiable, le verdict est indicatif.")
a,b,c,d=st.columns(4)
a.metric("Battements classés",len(pred)); b.metric("Groupe N prédit",normal); c.metric("Groupe S/V/F prédit",abnormal)
d.metric("Fréquence cardiaque",f"{verdict['heart_rate_bpm']:.0f} bpm" if np.isfinite(verdict['heart_rate_bpm']) else "—")
if len(x)/fs > 10:
    start=st.slider("Début de la fenêtre (s)",0.,max(0.,len(x)/fs-10),0.,step=.5)
else:
    start=0.
i,j=int(start*fs),min(len(x),int((start+10)*fs))
curve=pd.DataFrame({"Temps (s)":np.arange(i,j)/fs,"Amplitude (mV)":x[i:j]})
visible=pred[(pred.time_s>=start)&(pred.time_s<j/fs)].copy()
visible["Amplitude (mV)"]=x[np.clip(np.rint(visible.time_s*fs).astype(int),0,len(x)-1)]
visible["Classe prédite"]=visible.prediction.map({0:"N",1:"S/V/F"})
line=alt.Chart(curve).mark_line(color="#455a82").encode(x="Temps (s):Q",y="Amplitude (mV):Q")
marks=alt.Chart(visible).mark_circle(size=95).encode(x="time_s:Q",y="Amplitude (mV):Q",
        color=alt.Color("Classe prédite:N",scale=alt.Scale(domain=["N","S/V/F"],range=["#16836b","#cc4747"])),
        tooltip=["time_s:Q","Classe prédite:N","score:Q"])
st.altair_chart((line+marks).properties(height=350),use_container_width=True)
st.dataframe(pred,use_container_width=True)
st.download_button("Exporter les prédictions CSV",pred.to_csv(index=False),"predictions.csv","text/csv")
