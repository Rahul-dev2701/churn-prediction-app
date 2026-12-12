import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from model import ChurnNet

BASE = Path(__file__).parent

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")


@st.cache_resource
def load_artifacts():
    model = ChurnNet()
    model.load_state_dict(torch.load(BASE / "model.pth", map_location="cpu", weights_only=True))
    model.eval()
    with open(BASE / "labelencoder_gender.pkl", "rb") as f:
        gender_encoder = pickle.load(f)
    with open(BASE / "onehotencoder_geography.pkl", "rb") as f:
        geo_encoder = pickle.load(f)
    with open(BASE / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, gender_encoder, geo_encoder, scaler


def build_features(inputs, gender_encoder, geo_encoder, scaler):
    row = pd.DataFrame([{
        "CreditScore": inputs["credit_score"],
        "Gender": gender_encoder.transform([inputs["gender"]])[0],
        "Age": inputs["age"],
        "Tenure": inputs["tenure"],
        "Balance": inputs["balance"],
        "NumOfProducts": inputs["num_products"],
        "HasCrCard": inputs["has_card"],
        "IsActiveMember": inputs["is_active"],
        "EstimatedSalary": inputs["salary"],
    }])
    geo = pd.DataFrame(
        geo_encoder.transform(pd.DataFrame({"Geography": [inputs["geography"]]})),
        columns=geo_encoder.get_feature_names_out(["Geography"]),
    )
    features = pd.concat([row, geo], axis=1)
    # Column order must match what the scaler was fit on
    scaled = scaler.transform(features[scaler.feature_names_in_])
    return torch.tensor(scaled, dtype=torch.float32)


model, gender_encoder, geo_encoder, scaler = load_artifacts()

st.title("📉 Customer Churn Prediction (PyTorch)")
st.caption("Enter a customer's details to estimate how likely they are to leave the bank.")

col1, col2 = st.columns(2)
with col1:
    geography = st.selectbox("Geography", geo_encoder.categories_[0])
    gender = st.selectbox("Gender", gender_encoder.classes_)
    age = st.slider("Age", 18, 92, 40)
    tenure = st.slider("Tenure (years)", 0, 10, 5)
    num_products = st.slider("Number of products", 1, 4, 1)
with col2:
    credit_score = st.number_input("Credit score", 300, 900, 650)
    balance = st.number_input("Balance", min_value=0.0, value=60000.0, step=1000.0)
    salary = st.number_input("Estimated salary", min_value=0.0, value=50000.0, step=1000.0)
    has_card = int(st.selectbox("Has credit card", [1, 0], format_func=lambda v: "Yes" if v else "No"))
    is_active = int(st.selectbox("Is active member", [1, 0], format_func=lambda v: "Yes" if v else "No"))

threshold = st.sidebar.slider(
    "Decision threshold", 0.1, 0.9, 0.5, 0.05,
    help="Lower it to catch more at-risk customers at the cost of more false alarms.",
)

if st.button("Predict", type="primary"):
    X = build_features(
        dict(credit_score=credit_score, geography=geography, gender=gender, age=age,
             tenure=tenure, balance=balance, num_products=num_products,
             has_card=has_card, is_active=is_active, salary=salary),
        gender_encoder, geo_encoder, scaler,
    )
    with torch.no_grad():
        prob = float(model(X).item())

    st.subheader("Result")
    st.metric("Churn probability", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if prob >= threshold:
        st.error("This customer is likely to churn.")
    else:
        st.success("This customer is likely to stay.")
