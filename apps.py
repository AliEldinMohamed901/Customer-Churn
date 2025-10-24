import streamlit as st
import joblib
import numpy as np
import os

# Get current folder (where application.py is located)
BASE_DIR = os.path.dirname(__file__)

# Load the model and scaler
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

st.title("💳 Bank Customer Churn Prediction")

st.write("Enter customer details to predict if they will exit :( (churn) or stay :) :) :).")

# Input fields for features
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", min_value=0.0, value=10000.0, step=100.0)
num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=100.0)

# One-hot encoding for Geography
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
geo_germany = 1 if geography == "Germany" else 0
geo_spain = 1 if geography == "Spain" else 0

# One-hot encoding for Gender
gender = st.selectbox("Gender", ["Female", "Male"])
gender_male = 1 if gender == "Male" else 0

# Collect inputs into correct order
features = np.array([[credit_score, age, tenure, balance, num_products,
                      has_cr_card, is_active, estimated_salary,
                      geo_germany, geo_spain, gender_male]])

# Scale the inputs
features_scaled = scaler.transform(features)

# Predict
if st.button("Predict"):
    prediction = model.predict(features_scaled)[0]
    if prediction == 1:
        st.error("⚠️ The customer is likely to EXIT.")
    else:
        st.success("✅ The customer is likely to STAY.")
