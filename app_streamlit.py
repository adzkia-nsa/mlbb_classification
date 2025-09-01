import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_mlbb.joblib")

st.title("MLBB Classification")
kill = st.slider("Jumlah Kill",0,20)
assist = st.slider("Jumlah Assist",0,20)
death = st.slider("Jumlah Death",0,20)
true = st.slider("Jumlah True",0,20)

if st.button("Predict"):
	data_baru = pd.DataFrame([[kill,assist,death,true]],columns=["kill","assist","death","true"])
	st.success(f"Hasil Prediksi : {model.predict(data_baru)[0]}")
	st.balloons()