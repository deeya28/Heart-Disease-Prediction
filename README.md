# ❤️ Heart Disease Prediction

An end-to-end machine learning project that predicts the likelihood of heart disease from clinical measurements. It covers data exploration, cleaning, feature engineering, model training with experiment tracking and hyperparameter tuning, and deployment as an API and a public web app.

🔗 **Live app:** [Open the Streamlit app](https://heart-disease-prediction-air3zcm8zse6cwog97jg3b.streamlit.app/)

> ⚠️ **Disclaimer:** This is an educational project only. It is not medical advice. Please consult a doctor for any real health concern.

---

## 📊 Dataset

The Cleveland/UCI heart disease dataset from Kaggle: 303 patients, 13 clinical features, and a binary target (heart disease or not).

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (dataset code) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG result (dataset code) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels (0-3) |
| `thal` | Thallium stress test result |

---

## 🔄 Workflow

1. **Exploration (EDA):** distributions, class balance, and feature vs. target comparisons.
2. **Cleaning:** removed the duplicate row and checked unusual values in `thal` and `ca`.
3. **Feature engineering:** encoded categorical features, scaled numeric features, and added `max_hr_ratio` (`thalach / (220 - age)`).
4. **Modeling:** compared several classifiers using cross-validation.
5. **Tracking and tuning:** logged every run with **MLflow** and tuned hyperparameters with **Optuna**.
6. **Deployment:** a **FastAPI** prediction endpoint and a **Streamlit** web app, deployed on Streamlit Community Cloud.

Recall was the priority metric, because missing a patient with heart disease is the costly error in a screening setting. The app labels a patient "likely" at a predicted probability of 0.5 or higher.

---

## 📁 Project Structure

```
Heart-Disease-Prediction/
├── data/
│   ├── raw/                  original dataset
│   └── processed/            cleaned data
├── notebooks/                EDA, cleaning, modeling, tuning
├── models/                   saved model (heart_disease_model.joblib)
├── app/
│   ├── main.py               FastAPI prediction endpoint
│   └── streamlit_app.py      Streamlit web app
├── requirements.txt          minimal dependencies for deployment
├── requirements-dev.txt      full local environment
└── README.md
```

---

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/deeya28/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux
```

**3. Run the Streamlit app**

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**4. Run the FastAPI service (optional)**

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, choose `POST /predict`, and try this example:

```json
{
  "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
  "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
  "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}
```

The response contains `prediction`, `label`, and `probability`.

**5. View the experiments (optional)**

```bash
mlflow ui
```

---

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · MLflow · Optuna · FastAPI · Streamlit · Git/GitHub

---

## ⚠️ Limitations

- The dataset is small (303 rows), so results can vary with the train/test split.
- The model is for learning purposes and has not been validated for clinical use.

---

## 👥 Team

| Name | GitHub | Role |
|---|---|---|
| Diya | [@deeya28](https://github.com/deeya28) | EDA, visualization, data cleaning, model deployment |
| Jamine Khadka | [@jasmine-hub0](https://github.com/jasmine-hub0) | Feature engineering, modeling, model comparison |
| Aayushma Sapkota | [@AayushmaS123](https://github.com/AayushmaS123) | Experiment tracking (MLflow), hyperparameter tuning (Optuna), final testing |

**Mentor:** Bhupin Baral