"""
Heart Disease Risk Prediction System
=====================================
A Streamlit web app that predicts heart disease risk using a trained
Random Forest model. Users input 13 medical features and get an
instant prediction with probability and feature importance chart.

Author: Minor Project Team
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ─── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="centered"
)

# ─── Load the Trained Model ──────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the pre-trained Random Forest model from disk."""
    model = joblib.load("model/heart_model.pkl")
    return model

model = load_model()

# ─── App Title and Description ───────────────────────────────────
st.title("❤️ Heart Disease Risk Predictor")
st.markdown(
    "Enter your medical details below to check your heart disease risk. "
    "This tool uses a **Random Forest Classifier** trained on the "
    "Cleveland Heart Disease dataset."
)
st.divider()

# ─── Feature Names (same order as training data) ────────────────
feature_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

# ─── Sidebar: User Inputs ───────────────────────────────────────
st.sidebar.header("🩺 Patient Information")

# Age
age = st.sidebar.slider("Age (years)", 20, 80, 50)

# Sex
sex = st.sidebar.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")

# Chest Pain Type
# NOTE: In this dataset's encoding (Kaggle Cleveland):
#   0 = Asymptomatic (most common in LOW risk — counterintuitive but data-confirmed)
#   1 = Atypical Angina
#   2 = Non-anginal Pain
#   3 = Typical Angina (least common; more common in HIGH risk)
cp = st.sidebar.selectbox(
    "Chest Pain Type (cp)",
    options=[0, 1, 2, 3],
    format_func=lambda x: {
        0: "0 - Asymptomatic",
        1: "1 - Atypical Angina",
        2: "2 - Non-anginal Pain",
        3: "3 - Typical Angina"
    }[x]
)

# Resting Blood Pressure
trestbps = st.sidebar.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)

# Cholesterol
chol = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 600, 250)

# Fasting Blood Sugar
fbs = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120 mg/dl (fbs)",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Resting ECG
restecg = st.sidebar.selectbox(
    "Resting ECG Results (restecg)",
    options=[0, 1, 2],
    format_func=lambda x: {
        0: "0 - Normal",
        1: "1 - ST-T Wave Abnormality",
        2: "2 - Left Ventricular Hypertrophy"
    }[x]
)

# Max Heart Rate
thalach = st.sidebar.slider("Max Heart Rate Achieved (thalach)", 60, 220, 150)

# Exercise Induced Angina
exang = st.sidebar.selectbox(
    "Exercise Induced Angina (exang)",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# ST Depression (Oldpeak)
oldpeak = st.sidebar.slider("ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)

# Slope of ST Segment
slope = st.sidebar.selectbox(
    "Slope of Peak Exercise ST Segment",
    options=[0, 1, 2],
    format_func=lambda x: {
        0: "0 - Upsloping",
        1: "1 - Flat",
        2: "2 - Downsloping"
    }[x]
)

# Number of Major Vessels
# NOTE: Valid range is 0-3. Value 4 was used for missing data in the
# original UCI Cleveland dataset and has been removed to avoid bad predictions.
ca = st.sidebar.selectbox(
    "Number of Major Vessels Colored by Fluoroscopy (ca)",
    options=[0, 1, 2, 3]
)

# Thalassemia
thal = st.sidebar.selectbox(
    "Thalassemia (thal)",
    options=[0, 1, 2, 3],
    format_func=lambda x: {
        0: "0 - Normal",
        1: "1 - Fixed Defect",
        2: "2 - Reversible Defect",
        3: "3 - Reversible Defect"
    }[x]
)

# ─── Prepare Input and Predict ───────────────────────────────────
# Collect all inputs into a named DataFrame (same column order as training data)
input_data = pd.DataFrame(
    [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
    columns=feature_names
)

# ─── Predict Button ─────────────────────────────────────────────
if st.sidebar.button("🔍 Predict", use_container_width=True):
    # Get prediction and probability
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    # ─── Clinical Rule-Based Override ────────────────────────
    # The training dataset has only 303 samples, so extreme combinations
    # of risk factors are underrepresented. We apply a clinical safety
    # net based on well-established cardiology thresholds.
    # Each flag below is a proven independent high-risk marker.
    risk_flags = []
    if thalach <= 110:
        risk_flags.append(f"Max heart rate critically low ({thalach} bpm ≤ 110)")
    if oldpeak >= 3.0:
        risk_flags.append(f"Severe ST depression (oldpeak {oldpeak} ≥ 3.0)")
    if ca >= 3:
        risk_flags.append(f"Major vessels blocked: {ca} (≥ 3)")
    if exang == 1:
        risk_flags.append("Exercise-induced angina present")
    if slope == 2 and oldpeak >= 2.0:
        risk_flags.append("Downsloping ST + elevated ST depression")
    if thal in [2, 3] and ca >= 2:
        risk_flags.append(f"Thalassemia defect (thal={thal}) + {ca} blocked vessels")

    # Override: if ≥ 3 clinical red flags fire simultaneously, escalate to High Risk
    clinical_override = len(risk_flags) >= 3 and prediction == 0

    st.subheader("📊 Prediction Result")

    # ─── Display Result ──────────────────────────────────────
    if prediction == 1 or clinical_override:
        st.error("### ⚠️ High Risk of Heart Disease")
        st.metric(label="Risk Probability", value=f"{probability[1]*100:.1f}%")
        if clinical_override:
            st.warning(
                "**⚕️ Clinical Override Applied** — The ML model predicted Low Risk, "
                "but **multiple critical clinical thresholds were breached simultaneously**. "
                "This combination is outside the model's training distribution (303 samples). "
                "The following red flags were detected:\n\n" +
                "\n".join(f"- 🔴 {f}" for f in risk_flags)
            )
    else:
        st.success("### ✅ Low Risk of Heart Disease")
        st.metric(label="Safe Probability", value=f"{probability[0]*100:.1f}%")

    # ─── Probability Bar ─────────────────────────────────────
    st.subheader("📈 Prediction Probability")
    prob_df = pd.DataFrame({
        "Category": ["Low Risk", "High Risk"],
        "Probability": [probability[0], probability[1]]
    })
    st.bar_chart(prob_df.set_index("Category"), color=["#2ecc71"])

    # ─── Feature Importance Chart ────────────────────────────
    st.subheader("🏆 Feature Importance")
    st.markdown("*Which features matter most for the prediction:*")

    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="#3498db"
    )
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (Random Forest)")
    plt.tight_layout()
    st.pyplot(fig)

else:
    # Show instructions when the app first loads
    st.info(
        "👈 **Adjust the patient parameters in the sidebar** and click "
        "**Predict** to see the heart disease risk assessment."
    )

# ─── Footer ──────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚕️ **Disclaimer:** This tool is for educational purposes only. "
    "It is NOT a substitute for professional medical advice."
)
