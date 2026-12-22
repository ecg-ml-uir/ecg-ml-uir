"""Démonstrateur pédagogique ECG, hors ligne. Lancer : streamlit run app.py."""
from pathlib import Path
import io
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from src.inference import load_artifact, predict_signal

st.set_page_config(page_title="ECG ML | UIR", page_icon="♥", layout="wide")
st.title("ECG ML")
st.caption("Projet intégré de Machine Learning · UIR | Analyse de battements hors ligne")
st.info("Démonstrateur de recherche : ce modèle n'est pas un dispositif médical et ses prédictions ne sont pas des diagnostics.")

path = Path("outputs/models/xgb_ds1.joblib")
if not path.exists():
    st.error("Entraînez d'abord le modèle local sur DS1.")
    st.code("python main.py --peaks nk_neurokit --model xgb --save-model outputs/models/xgb_ds1.joblib")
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
a,b,c=st.columns(3)
a.metric("Battements classés",len(pred)); b.metric("Groupe N prédit",normal); c.metric("Groupe S/V/F prédit",abnormal)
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
