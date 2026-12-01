import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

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
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        st.error(f"Could not reach the API. Is it running? ({error})")
    else:
        probability = result["probability"]
        st.metric("Estimated probability of heart disease", f"{probability:.0%}")
        st.progress(min(max(probability, 0.0), 1.0))
        if result["prediction"] == 1:
            st.error(result["label"])
        else:
            st.success(result["label"])
        st.caption("Please consult a doctor for any real health concern.")