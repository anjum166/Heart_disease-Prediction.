import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page aesthetic configuration
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fc;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #e43e3e;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    h1 {
        color: #1e3a8a;
        text-align: center;
        font-family: 'Inter', sans-serif;
    }
    .prediction-healthy {
        background-color: #d1fae5;
        color: #065f46;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .prediction-disease {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .subtitle {
        text-align: center;
        color: #64748b;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("<h1>Heart Disease Prediction System ❤️</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Evaluate your risk of heart disease based on clinical parameters.</p>", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    model_path = "logistic_regression_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error("⚠️ Model file not found. Please ensure `logistic_regression_model.pkl` exists in the directory.")
    st.info("Run `python train_model.py` to generate the model first.")
    st.stop()

# Build the form
with st.form("prediction_form"):
    st.subheader("Patient Clinical Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
        cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], help="0: Typical Angina, 1: Atypical Angina, 2: Non-anginal, 3: Asymptomatic")
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
        chol = st.number_input("Serum Cholestoral in mg/dl", min_value=100, max_value=600, value=200)
    
    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[0, 1], format_func=lambda x: "True" if x == 1 else "False")
        restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2], help="0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy")
        thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        
    with col3:
        slope = st.selectbox("Slope of peak exercise ST segment", options=[0, 1, 2], help="0: Upsloping, 1: Flat, 2: Downsloping")
        ca = st.selectbox("Number of major vessels (ca)", options=[0, 1, 2, 3, 4], help="Colored by flourosopy")
        thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], help="1: Normal, 2: Fixed defect, 3: Reversable defect")
        
    st.markdown("<br>", unsafe_allow_html=True)
    submit_button = st.form_submit_button(label="Analyze Risk Profile")

# Handle prediction
if submit_button:
    # Compile features to match training data
    features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    try:
        prediction = model.predict(features)
        probability = model.predict_proba(features)[0]
        
        st.markdown("---")
        st.subheader("Diagnostic Assessment")
        
        if prediction[0] == 0:
            st.markdown(f"<div class='prediction-healthy'>✅ The model predicts the person DOES NOT have a heart disease. <br> <span style='font-size:16px;font-weight:normal;'>Confidence Rating: {probability[0]*100:.1f}%</span></div>", unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f"<div class='prediction-disease'>⚠️ The model predicts the person HAS heart disease. <br> <span style='font-size:16px;font-weight:normal;'>Risk Confidence: {probability[1]*100:.1f}%</span></div>", unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")
        st.info("Please ensure that the model expects exactly 13 features matching the input layout.")
