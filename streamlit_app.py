"""
streamlit_app.py
-----------------
Standalone Streamlit demo for the Telco Customer Churn MLOps project.

This app is self-contained: on first load it downloads the public Telco
churn dataset, trains an XGBoost model in memory (cached so it only runs
once per deployment), and then lets a visitor enter a customer profile
and get a live churn prediction — recruiter-friendly, no external
infra (API server / MLflow / DVC) required to see it working.

Run locally:
    streamlit run streamlit_app.py

Deploy:
    Push this file + requirements.txt to a GitHub repo and point
    Streamlit Community Cloud at streamlit_app.py.
"""

import time

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

FEATURE_ORDER = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}


# ── Data + model (cached so this runs once per deployment) ────────────────────
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    resp = requests.get(DATASET_URL, timeout=30)
    resp.raise_for_status()
    from io import StringIO
    return pd.read_csv(StringIO(resp.text))


@st.cache_resource(show_spinner=False)
def train_model():
    df = load_data()
    df = df.drop(columns=["customerID"], errors="ignore").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df = df.dropna()

    encoders = {}
    cat_cols = [c for c in df.select_dtypes("object").columns if c != "Churn"]
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, verbosity=0,
    )
    model.fit(X_train_s, y_train)

    proba_test = model.predict_proba(X_test_s)[:, 1]
    pred_test = (proba_test >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, pred_test),
        "f1": f1_score(y_test, pred_test),
        "roc_auc": roc_auc_score(y_test, proba_test),
    }
    importances = dict(zip(X.columns, model.feature_importances_))

    return model, scaler, encoders, list(X.columns), metrics, importances


def preprocess_input(raw: dict, encoders: dict, scaler: StandardScaler, feature_order: list) -> np.ndarray:
    df = pd.DataFrame([raw])[feature_order]
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col].astype(str))
    return scaler.transform(df)


def risk_level(p: float) -> str:
    return "HIGH" if p >= 0.70 else "MEDIUM" if p >= 0.40 else "LOW"


# ── UI ──────────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Prediction")
st.caption(
    "MLOps-style churn prediction demo — model is trained live on the public "
    "IBM Telco Customer Churn dataset (cached after first load)."
)

with st.spinner("Loading dataset and training model (first visit only)…"):
    model, scaler, encoders, feature_order, metrics, importances = train_model()

col1, col2, col3 = st.columns(3)
col1.metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
col2.metric("Test F1-score", f"{metrics['f1']:.3f}")
col3.metric("Test Accuracy", f"{metrics['accuracy']:.3f}")

st.divider()

tab_predict, tab_batch, tab_about = st.tabs(["🔮 Predict", "📄 Batch (CSV)", "ℹ️ About"])

# ── Single prediction tab ─────────────────────────────────────────────────────
with tab_predict:
    st.subheader("Enter customer details")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", OPTIONS["gender"])
            senior = st.selectbox("Senior Citizen", OPTIONS["SeniorCitizen"])
            partner = st.selectbox("Partner", OPTIONS["Partner"])
            dependents = st.selectbox("Dependents", OPTIONS["Dependents"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", OPTIONS["PhoneService"])
        with c2:
            multiline = st.selectbox("Multiple Lines", OPTIONS["MultipleLines"])
            internet = st.selectbox("Internet Service", OPTIONS["InternetService"])
            security = st.selectbox("Online Security", OPTIONS["OnlineSecurity"])
            backup = st.selectbox("Online Backup", OPTIONS["OnlineBackup"])
            device_protect = st.selectbox("Device Protection", OPTIONS["DeviceProtection"])
            tech_support = st.selectbox("Tech Support", OPTIONS["TechSupport"])
        with c3:
            stream_tv = st.selectbox("Streaming TV", OPTIONS["StreamingTV"])
            stream_movies = st.selectbox("Streaming Movies", OPTIONS["StreamingMovies"])
            contract = st.selectbox("Contract", OPTIONS["Contract"])
            paperless = st.selectbox("Paperless Billing", OPTIONS["PaperlessBilling"])
            payment = st.selectbox("Payment Method", OPTIONS["PaymentMethod"])
            monthly = st.number_input("Monthly Charges ($)", 0.0, 500.0, 70.35)

        total = st.number_input("Total Charges ($)", 0.0, 20000.0, float(monthly) * max(tenure, 1))
        submitted = st.form_submit_button("Predict churn", use_container_width=True)

    if submitted:
        raw = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiline, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device_protect, "TechSupport": tech_support,
            "StreamingTV": stream_tv, "StreamingMovies": stream_movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
        t0 = time.perf_counter()
        X = preprocess_input(raw, encoders, scaler, feature_order)
        proba = float(model.predict_proba(X)[0][1])
        latency = (time.perf_counter() - t0) * 1000
        pred = proba >= 0.5
        risk = risk_level(proba)
        rev_loss = proba * 65 * 12 if pred else 0.0

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Churn probability", f"{proba:.1%}")
        r2.metric("Prediction", "Will churn" if pred else "Will stay")
        r3.metric("Risk level", risk)
        r4.metric("Est. revenue at risk", f"${rev_loss:,.0f}")
        st.caption(f"Inference latency: {latency:.1f} ms")

        if risk == "HIGH":
            st.error("⚠️ High churn risk — recommend proactive retention outreach.")
        elif risk == "MEDIUM":
            st.warning("This customer shows moderate churn risk.")
        else:
            st.success("Low churn risk.")

# ── Batch prediction tab ──────────────────────────────────────────────────────
with tab_batch:
    st.subheader("Upload a CSV for batch predictions")
    st.caption(f"Required columns: {', '.join(FEATURE_ORDER)}")
    file = st.file_uploader("CSV file", type=["csv"])
    if file is not None:
        batch_df = pd.read_csv(file)
        missing = set(FEATURE_ORDER) - set(batch_df.columns)
        if missing:
            st.error(f"Missing columns: {sorted(missing)}")
        else:
            X_batch = preprocess_input_batch = batch_df[FEATURE_ORDER].copy()
            for col, le in encoders.items():
                X_batch[col] = le.transform(X_batch[col].astype(str))
            X_scaled = scaler.transform(X_batch)
            probs = model.predict_proba(X_scaled)[:, 1]
            out = batch_df.copy()
            out["churn_probability"] = np.round(probs, 4)
            out["churn_prediction"] = probs >= 0.5
            out["risk_level"] = [risk_level(p) for p in probs]
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download results as CSV",
                out.to_csv(index=False).encode(),
                "churn_predictions.csv",
                "text/csv",
            )

# ── About tab ─────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
This demo is a lightweight front-end for a full MLOps churn-prediction
project, which additionally includes:

- **FastAPI service** (`/predict`, `/predict/batch`, `/metrics`, `/reload`)
- **MLflow** experiment tracking + model registry
- **Drift monitoring** (PSI-based) comparing production traffic to the
  training distribution
- **DVC** data versioning
- **Docker** deployment and a full **pytest** test suite

This Streamlit app trains the same model architecture (XGBoost) live on
the public **IBM Telco Customer Churn** dataset so it can be explored
without standing up the rest of the infrastructure.
        """
    )
    st.subheader("Top features driving churn (this session's model)")
    imp_df = (
        pd.DataFrame(importances.items(), columns=["feature", "importance"])
        .sort_values("importance", ascending=False)
        .head(10)
    )
    st.bar_chart(imp_df.set_index("feature"))
