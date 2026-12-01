from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "heart_disease_model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Heart Disease Prediction API")


class Patient(BaseModel):
    age: int = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1, description="1 = male, 0 = female")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type")
    trestbps: int = Field(..., ge=50, le=250, description="Resting blood pressure")
    chol: int = Field(..., ge=100, le=600, description="Cholesterol")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120")
    restecg: int = Field(..., ge=0, le=2)
    thalach: int = Field(..., ge=60, le=220, description="Max heart rate")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=0, le=7)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=3, description="Number of major vessels")
    thal: int = Field(..., ge=1, le=3)


@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API is running"}


@app.post("/predict")
def predict(patient: Patient):
    data = pd.DataFrame([patient.model_dump()])
    data["max_hr_ratio"] = data["thalach"] / (220 - data["age"])
    probability = float(model.predict_proba(data)[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "prediction": prediction,
        "label": "Heart disease likely" if prediction == 1 else "Heart disease unlikely",
        "probability": round(probability, 4),
    }