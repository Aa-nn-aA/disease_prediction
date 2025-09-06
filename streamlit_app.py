import streamlit as st
import joblib
import pandas as pd

model = joblib.load("rf_pipeline.joblib")
st.title("Diabetes Risk Predictor (Demo)")

pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose", 0, 300, 120)
bp = st.number_input("Blood Pressure", 0, 200, 70)
skin = st.number_input("Skin Thickness", 0, 100, 20)
insulin = st.number_input("Insulin", 0, 900, 79)
bmi = st.number_input("BMI", 0.0, 70.0, 25.5)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 5.0, 0.5)
age = st.number_input("Age", 1, 120, 30)

if st.button("Predict"):
    X = pd.DataFrame([{
        "Pregnancies": pregnancies, "Glucose": glucose,
        "BloodPressure": bp, "SkinThickness": skin, "Insulin": insulin,
        "BMI": bmi, "DiabetesPedigreeFunction": dpf, "Age": age
    }])
    proba = model.predict_proba(X)[0,1]
    st.write(f"Risk probability: {proba:.2f}")
    st.write("Prediction: " + ("Diabetes" if proba >= 0.5 else "No Diabetes"))
