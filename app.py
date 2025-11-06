# 🌾 Crop Yield Prediction Dashboard (Simple Version)
# Author: Theophile Niyomungeri

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ----------------------------------------------------
# 1️⃣ PAGE CONFIGURATION
# ----------------------------------------------------
st.set_page_config(page_title="Crop Yield Prediction Dashboard", layout="wide")
st.title("🌾 Crop Yield Prediction Dashboard")
st.markdown("""
Compare predictions from **two pre-trained models** that estimate **Crop Yield** based on **Temperature**.  
Enter a temperature below and see predictions from both models instantly.
""")

# ----------------------------------------------------
# 2️⃣ LOAD MODELS
# ----------------------------------------------------
try:
    model1 = joblib.load("model1.pkl")
    model2 = joblib.load("model2.pkl")
    st.success("✅ Both models loaded successfully!")
except Exception as e:
    st.error("⚠️ Error loading models. Make sure 'model1.pkl' and 'model2.pkl' are in this folder.")
    st.stop()

# ----------------------------------------------------
# 3️⃣ USER INPUT
# ----------------------------------------------------
st.sidebar.header("🌡 Temperature Input")
temp_input = st.sidebar.number_input(
    "Enter Temperature (°C):",
    min_value=0.0,
    max_value=100.0,
    value=5.0,
    step=0.1
)

# ----------------------------------------------------
# 4️⃣ MAKE PREDICTIONS
# ----------------------------------------------------
try:
    pred1 = model1.predict(np.array([[temp_input]]))[0]
    pred2 = model2.predict(np.array([[temp_input]]))[0]
except Exception as e:
    st.error("⚠️ Error making predictions. Check model input format.")
    st.stop()

# ----------------------------------------------------
# 5️⃣ DISPLAY RESULTS
# ----------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Model 1 Prediction", f"{pred1:.2f}")
col2.metric("Model 2 Prediction", f"{pred2:.2f}")
col3.metric("Difference", f"{abs(pred1 - pred2):.2f}")

# ----------------------------------------------------
# 6️⃣ SUMMARY TABLE
# ----------------------------------------------------
summary = pd.DataFrame({
    "Model": ["Model 1", "Model 2"],
    "Predicted Crop Yield": [pred1, pred2]
})
st.subheader("📋 Prediction Summary")
st.table(summary)

st.success("✅ Prediction complete! You can now compare both models' results.")
