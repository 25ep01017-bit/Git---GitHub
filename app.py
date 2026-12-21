
import streamlit as st
import pandas as pd
import joblib

# Medical disclaimer
st.warning(
    "**Disclaimer:** This application is developed "
    "for educational purposes only. It is not a medical "
    "diagnostic tool and should not be used to make "
    "medical decisions. Always consult a qualified "
    "healthcare professional for medical advice.",
    icon="⚠️"
)

# Load trained model and preprocessing files
model = joblib.load("heart_disease_model (2).pkl")
scaler = joblib.load("scaler (1).pkl")
expected_columns = joblib.load("columns (1).pkl")

st.title("Heart Disease Prediction")
st.markdown("Provide the following details")

# Input fields
age = st.slider("Age", 18, 100, 40)

chest_pain = st.selectbox(
    "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"]
)

sex = st.selectbox("Sex", ["M", "F"])

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)", 80, 200, 120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)", 100, 600, 200
)

FastingBS = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL", [0, 1]
)

RestingECG = st.selectbox(
    "Resting ECG", ["Normal", "ST", "LVH"]
)

MaxHR = st.slider("Max Heart Rate", 60, 220, 150)

ExerciseAngina = st.selectbox(
    "Exercise-Induced Angina", ["Y", "N"]
)

Oldpeak = st.slider(
    "Oldpeak (ST Depression)", 0.0, 6.0, 1.0
)

ST_Slope = st.selectbox(
    "ST Slope", ["Up", "Flat", "Down"]
)

# Prediction button
if st.button("Predict"):

    raw_input = {
        "Age": age,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": FastingBS,
        "RestingECG_" + RestingECG: 1,
        "MaxHR": MaxHR,
        "ExerciseAngina_" + ExerciseAngina: 1,
        "Oldpeak": Oldpeak,
        "ST_Slope_" + ST_Slope: 1
    }

    # Convert input into DataFrame
    input_df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Arrange columns in correct order
    input_df = input_df[expected_columns]

    # Scale input data
    scaled_input = scaler.transform(input_df)

    # Generate prediction
    prediction = model.predict(scaled_input)[0]

    # Calculate probability
    probabilities = model.predict_proba(scaled_input)[0]

    high_risk_index = list(model.classes_).index(1)
    high_risk_probability = (
        probabilities[high_risk_index] * 100
    )

    # Display results
    st.subheader("Prediction Result")

    st.metric(
        "Estimated High-Risk Probability",
        f"{high_risk_probability:.2f}%"
    )

    if prediction == 1:
        st.error("🔴 High Risk of Heart Disease")
    else:
        st.success("🟢 Low Risk of Heart Disease")
