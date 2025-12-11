import streamlit as st
import numpy as np
import joblib

model = joblib.load("rock_vs_mine_model.pkl")

st.title("Rock vs Mine (Sonar) — Prediction")
st.write("Enter 60 sonar feature values as comma-separated numbers:")

vals = st.text_area("Values (comma-separated)", height=120, placeholder="e.g. 0.020,0.017,...")

if st.button("Predict"):
    try:
        arr = np.array([float(x) for x in vals.split(",")])
        if arr.size != 60:
            st.error(f"Expected 60 features but got {arr.size}.")
        else:
            pred = model.predict(arr.reshape(1, -1))[0]
            st.success(f"Prediction: **{pred}**")
    except Exception as e:
        st.error(f"Error: {e}")
