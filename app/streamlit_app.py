import os
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

# If API_URL is set, the app calls the FastAPI backend.
# If not (for example when deployed), it loads the model directly.
API_URL = os.getenv("API_URL")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "heart_disease_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_local(payload: dict) -> dict:
    data = pd.DataFrame([payload])
    data["max_hr_ratio"] = data["thalach"] / (220 - data["age"])
    probability = float(load_model().predict_proba(data)[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "prediction": prediction,
        "label": "Heart disease likely" if prediction == 1 else "Heart disease unlikely",
        "probability": round(probability, 4),
    }


def predict_api(payload: dict) -> dict:
    response = requests.post(API_URL, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")
st.title("Heart Disease Risk Prediction")
st.caption("Educational project only. This is not medical advice.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 55)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest pain type (dataset code)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 50, 250, 130)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", ["No", "Yes"])
    restecg = st.selectbox("Resting ECG result (dataset code)", [0, 1, 2])

with col2:
    thalach = st.number_input("Maximum heart rate achieved", 60, 220, 150)
    exang = st.selectbox("Exercise-induced angina", ["No", "Yes"])
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    slope = st.selectbox("Slope of peak exercise ST segment (dataset code)", [0, 1, 2])
    ca = st.selectbox("Number of major vessels (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Thallium stress test result (dataset code)", [1, 2, 3])

if st.button("Predict", type="primary"):
    payload = {
        "age": int(age),
        "sex": 1 if sex == "Male" else 0,
        "cp": int(cp),
        "trestbps": int(trestbps),
        "chol": int(chol),
        "fbs": 1 if fbs == "Yes" else 0,
        "restecg": int(restecg),
        "thalach": int(thalach),
        "exang": 1 if exang == "Yes" else 0,
        "oldpeak": float(oldpeak),
        "slope": int(slope),
        "ca": int(ca),
        "thal": int(thal),
    }
    try:
        result = predict_api(payload) if API_URL else predict_local(payload)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
    else:
        probability = result["probability"]
        st.metric("Estimated probability of heart disease", f"{probability:.0%}")
        st.progress(min(max(probability, 0.0), 1.0))
        if result["prediction"] == 1:
            st.error(result["label"])
        else:
            st.success(result["label"])
        st.caption("Please consult a doctor for any real health concern.")