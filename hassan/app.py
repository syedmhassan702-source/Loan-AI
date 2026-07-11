import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ----------------------------------------------------------------------
# Page Setup
# ----------------------------------------------------------------------
st.set_page_config(page_title="Loan Approval Predictor", page_icon="💰", layout="centered")

st.title("💰 Loan Approval Prediction")
st.write("Fill in the applicant details below and get a real-time prediction from the trained ANN model.")

# ----------------------------------------------------------------------
# Load Model and Preprocessing Files (cached so it only loads once)
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model("loan_approval_ann_model.h5")
    encoders = joblib.load("label_encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    cat_fill_values = joblib.load("cat_fill_values.pkl")
    num_fill_values = joblib.load("num_fill_values.pkl")
    return model, encoders, feature_columns, cat_fill_values, num_fill_values

model, encoders, feature_columns, cat_fill_values, num_fill_values = load_artifacts()

# ----------------------------------------------------------------------
# Sidebar - Model Info
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About the Model")
    st.write("**Type:** Artificial Neural Network (ANN)")
    st.write("**Layers:** Dense(16) → Dropout → Dense(8) → Dense(1)")
    st.write("**Task:** Binary Classification (Approved / Rejected)")
    st.write("**Framework:** TensorFlow / Keras")
    total_params = model.count_params()
    st.write(f"**Total Parameters:** {total_params:,}")

# ----------------------------------------------------------------------
# Input Form
# ----------------------------------------------------------------------
st.subheader("📋 Applicant Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", encoders["Gender"].classes_)
    married = st.selectbox("Married", encoders["Married"].classes_)
    dependents = st.selectbox("Dependents", encoders["Dependents"].classes_)
    education = st.selectbox("Education", encoders["Education"].classes_)
    self_employed = st.selectbox("Self Employed", encoders["Self_Employed"].classes_)
    property_area = st.selectbox("Property Area", encoders["Property_Area"].classes_)

with col2:
    applicant_income = st.number_input("Applicant Income", min_value=0, value=5000, step=100)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0, step=100)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=150, step=10)
    loan_amount_term = st.number_input("Loan Amount Term (in days)", min_value=0, value=360, step=10)
    credit_history = st.selectbox("Credit History", [1.0, 0.0],
                                   format_func=lambda x: "Good (1)" if x == 1.0 else "Bad (0)")

st.markdown("---")

# ----------------------------------------------------------------------
# Predict Button
# ----------------------------------------------------------------------
if st.button("🔍 Predict Loan Status", use_container_width=True):

    # Build a single-row dataframe from the form inputs
    input_dict = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
    }
    input_df = pd.DataFrame([input_dict])

    # Fill any missing values the same way training data was filled
    for col, fill_val in cat_fill_values.items():
        input_df[col] = input_df[col].fillna(fill_val)
    for col, fill_val in num_fill_values.items():
        input_df[col] = input_df[col].fillna(fill_val)

    # Encode categorical columns using the SAME encoders used during training
    for col in ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]:
        input_df[col] = encoders[col].transform(input_df[col])

    # Make sure the column order matches what the model was trained on
    input_df = input_df[feature_columns]

    # Predict
    probability = model.predict(input_df, verbose=0)[0][0]
    predicted_class = 1 if probability >= 0.5 else 0
    predicted_label = encoders["Loan_Status"].inverse_transform([predicted_class])[0]

    # ------------------------------------------------------------------
    # Show Result
    # ------------------------------------------------------------------
    st.subheader("📊 Prediction Result")

    if predicted_label == "Y":
        st.success(f"✅ Loan Status: **Approved**")
    else:
        st.error(f"❌ Loan Status: **Rejected**")

    confidence = probability if predicted_class == 1 else (1 - probability)

    st.write("**Model Confidence**")
    st.progress(float(confidence))
    st.write(f"{confidence * 100:.2f}% confident in this prediction")

    st.write("**Raw Approval Probability (0 = Rejected, 1 = Approved)**")
    st.write(f"{probability:.4f}")
