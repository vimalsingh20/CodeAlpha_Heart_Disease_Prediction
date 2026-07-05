import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ---------------- LOAD MODEL ---------------- #

with open("heart_model.pickle", "rb") as file:
    model = pickle.load(file)

with open("remaining_features_mean.pickle", "rb") as file:
    remaining_means = pickle.load(file)

# ---------------- TITLE ---------------- #

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Enter the patient's medical information below and click **Predict**."
)

st.divider()

# ---------------- INPUTS ---------------- #

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30,
    step=1
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

sex = 1 if sex == "Male" else 0

cp = st.selectbox(
    "Chest Pain Type",
    [
        "Typical Angina",
        "Atypical Angina",
        "Non-anginal Pain",
        "Asymptomatic"
    ]
)

cp_mapping = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}

cp = cp_mapping[cp]

trestbps = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=80,
    max_value=250,
    value=120,
    step=1
)

chol = st.number_input(
    "Serum Cholesterol (mg/dl)",
    min_value=100,
    max_value=600,
    value=200,
    step=1
)

thalach = st.number_input(
    "Maximum Heart Rate Achieved",
    min_value=60,
    max_value=250,
    value=150,
    step=1
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    step=0.1
)

st.divider()

# ---------------- PREDICTION ---------------- #

if st.button("Predict"):

    input_features = [
        age,
        sex,
        cp,
        trestbps,
        chol,
        thalach,
        oldpeak
    ] + list(remaining_means.values())

    input_array = np.array([input_features])

    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0]

    no_risk = probability[0] * 100
    high_risk = probability[1] * 100

    st.subheader("🩺 Prediction Result")

    st.metric(
        label="Heart Disease Risk",
        value=f"{high_risk:.2f}%"
    )

    st.progress(int(high_risk))

    st.write(f"🟢 **No Heart Disease Probability:** {no_risk:.2f}%")
    st.write(f"🔴 **Heart Disease Probability:** {high_risk:.2f}%")

    if high_risk < 30:
        st.success("🟢 Risk Level : Low")

    elif high_risk < 70:
        st.warning("🟡 Risk Level : Moderate")

    else:
        st.error("🔴 Risk Level : High")

 