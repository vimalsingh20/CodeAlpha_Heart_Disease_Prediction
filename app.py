import streamlit as st
import pickle
import numpy as np


st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


st.markdown("""
<style>

.main{
    background-color:#f7f9fc;
}

.block-container{
    padding-top:2rem;
}

h1{
    text-align:center;
    color:#d90429;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    font-size:20px;
    font-weight:bold;
    background:#d90429;
    color:white;
    border:none;
}

.stButton>button:hover{
    background:#b00020;
}

.result-card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 0px 12px rgba(0,0,0,0.12);
}

.small-card{
    background:#ffffff;
    padding:15px;
    border-radius:12px;
    text-align:center;
    box-shadow:0px 0px 8px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)


with open("heart_model.pickle","rb") as file:
    model=pickle.load(file)

with open("remaining_features_mean.pickle","rb") as file:
    remaining_means=pickle.load(file)

# ---------------- HEADER ---------------- #

st.title("❤️ Heart Disease Prediction System")

st.markdown(
"""
<center>
Predict the likelihood of heart disease using patient medical information.
</center>
""",
unsafe_allow_html=True
)

st.divider()

col1,col2=st.columns(2)

with col1:

    age=st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )

    cp=st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ]
    )

    trestbps=st.number_input(
        "Resting Blood Pressure",
        min_value=80,
        max_value=250,
        value=120
    )

    oldpeak=st.number_input(
        "Oldpeak",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

with col2:

    sex=st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    chol=st.number_input(
        "Serum Cholesterol",
        min_value=100,
        max_value=600,
        value=200
    )

    thalach=st.number_input(
        "Maximum Heart Rate",
        min_value=60,
        max_value=250,
        value=150
    )

sex=1 if sex=="Male" else 0

cp_mapping={
    "Typical Angina":0,
    "Atypical Angina":1,
    "Non-anginal Pain":2,
    "Asymptomatic":3
}

cp=cp_mapping[cp]

st.divider()

predict=st.button("🔍 Predict Heart Disease")

if predict:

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
    heart_risk = probability[1] * 100

    st.divider()

    st.subheader("🩺 Prediction Result")

    # Main Metric
    st.metric(
        label="Heart Disease Risk",
        value=f"{heart_risk:.2f}%"
    )

    # Progress Bar
    st.progress(int(heart_risk))

    st.write("")

    # Probability Cards
    col1, col2 = st.columns(2)

    with col1:
        st.success(
            f"""
### 🟢 No Heart Disease

## {no_risk:.2f}%
"""
        )

    with col2:
        st.error(
            f"""
### 🔴 Heart Disease

## {heart_risk:.2f}%
"""
        )

    st.write("")

    # Risk Level

    if heart_risk < 30:

        st.success("🟢 Risk Level : LOW")

        st.info(
            """
### 💡 Recommendation

✔ Maintain a healthy lifestyle.

✔ Exercise regularly.

✔ Eat a balanced diet.

✔ Continue routine health checkups.
"""
        )

    elif heart_risk < 70:

        st.warning("🟡 Risk Level : MODERATE")

        st.info(
            """
### 💡 Recommendation

✔ Improve diet and exercise.

✔ Monitor blood pressure and cholesterol.

✔ Consult a doctor if symptoms persist.
"""
        )

    else:

        st.error("🔴 Risk Level : HIGH")

        st.warning(
            """
### ⚠ Recommendation

✔ Consult a cardiologist.

✔ ECG and blood tests are recommended.

✔ Avoid self diagnosis.

✔ Follow medical advice immediately.
"""
        )

    st.divider()

    st.caption(
        "⚠ This prediction is generated using a Machine Learning model and is intended for educational purposes only. It should not be considered a medical diagnosis."
    )