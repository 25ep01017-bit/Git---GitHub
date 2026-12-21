
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    color: #d9edf7;
    font-size: 16px;
}

.section-title {
    color: #12344d;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.result-card {
    background: white;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 18px rgba(20, 50, 80, 0.07);
    text-align: center;
    margin-top: 15px;
}

.probability {
    font-size: 48px;
    font-weight: 800;
    color: #176b87;
    margin: 8px 0;
}

.result-label {
    font-size: 21px;
    font-weight: 700;
    margin-top: 12px;
}

.small-note {
    color: #64748b;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(120deg, #176b87, #123c69);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #176b87;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("heart_disease_model (2).pkl")
scaler = joblib.load("scaler (1).pkl")
expected_columns = joblib.load("columns (1).pkl")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>❤️ Heart Disease Prediction</h1>
    <p>
        Machine Learning Based Heart Health Assessment
        <br>
        Enter the required details to generate a model prediction.
    </p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational purpose only. This application is not a "
    "medical diagnostic tool. Its predictions must not be "
    "used for medical decisions. Consult a qualified "
    "healthcare professional for medical advice.",
    icon="⚠️"
)


# --------------------------------------------------
# PATIENT INPUT FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Patient Information</div>',
    unsafe_allow_html=True
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Basic Information")

        age = st.slider(
            "Age",
            18, 100, 40
        )

        sex = st.selectbox(
            "Sex",
            ["M", "F"]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

        st.markdown("#### Clinical Measurements")

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80, 200, 120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            100, 600, 200
        )

        FastingBS = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1]
        )

    with col2:

        st.markdown("#### Heart Health Indicators")

        RestingECG = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

        MaxHR = st.slider(
            "Maximum Heart Rate",
            60, 220, 150
        )

        ExerciseAngina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"]
        )

        Oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0, 6.0, 1.0
        )

        ST_Slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    submitted = st.form_submit_button(
        "Generate Prediction"
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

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

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    probabilities = model.predict_proba(scaled_input)[0]

    high_risk_index = list(model.classes_).index(1)

    high_risk_probability = (
        probabilities[high_risk_index] * 100
    )

    # Save result so it remains visible after reruns
    st.session_state["prediction"] = int(prediction)
    st.session_state["probability"] = float(
        high_risk_probability
    )

    st.session_state["patient_details"] = {
        "Age": age,
        "Sex": sex,
        "Chest Pain": chest_pain,
        "Resting BP": resting_bp,
        "Cholesterol": cholesterol,
        "Maximum Heart Rate": MaxHR
    }


# --------------------------------------------------
# RESULTS DASHBOARD
# --------------------------------------------------

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    probability = st.session_state["probability"]

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Prediction Dashboard</div>',
        unsafe_allow_html=True
    )

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.markdown(
            f"""
            <div class="result-card">
                <div style="color:#64748b; font-size:16px;">
                    Estimated High-Risk Probability
                </div>
                <div class="probability">
                    {probability:.2f}%
                </div>
                <div class="small-note">
                    Model-estimated probability of class 1
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(int(round(probability)))

    with result_col2:

        st.markdown(
            '<div class="result-card">',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.markdown(
                '<div class="result-label" '
                'style="color:#dc2626;">'
                '🔴 High Risk Classification'
                '</div>',
                unsafe_allow_html=True
            )

            st.error(
                "The model classified this input as class 1."
            )

        else:

            st.markdown(
                '<div class="result-label" '
                'style="color:#059669;">'
                '🟢 Low Risk Classification'
                '</div>',
                unsafe_allow_html=True
            )

            st.success(
                "The model classified this input as class 0."
            )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    # Patient summary
    st.markdown("### Patient Input Summary")

    details = st.session_state["patient_details"]

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    summary_col1.metric("Age", details["Age"])
    summary_col2.metric("Resting BP", details["Resting BP"])
    summary_col3.metric("Cholesterol", details["Cholesterol"])

    summary_col1.metric("Sex", details["Sex"])
    summary_col2.metric("Chest Pain", details["Chest Pain"])
    summary_col3.metric("Maximum HR", details["Maximum Heart Rate"])

    st.caption(
        "The displayed probability is a model output, not a "
        "clinically validated measure of actual heart disease risk."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        <b>Heart Disease Prediction System</b>
        <br>
        Machine Learning Project | Educational Use Only
        <br>
        © 2026
    </div>
    """,
    unsafe_allow_html=True
)

