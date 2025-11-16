import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

st.title("💧 Water Outbreak Prediction using LSTM")

# Load model
@st.cache_resource
def load_lstm_model():
    return load_model("typhoid_lstm_model.keras")

model = load_lstm_model()

st.write("Enter the water parameters:")

pH = st.number_input("pH Level", 0.0, 14.0, 7.0)
turbidity = st.number_input("Turbidity (NTU)", 0.0, 500.0, 2.0)
temperature = st.number_input("Temperature (°C)", 0.0, 60.0, 25.0)
tds = st.number_input("TDS (ppm)", 0.0, 2000.0, 150.0)
do = st.number_input("Dissolved Oxygen (mg/L)", 0.0, 20.0, 7.0)

if st.button("Predict"):
    input_data = np.array([[pH, turbidity, temperature, tds, do]])

    # LSTM expects 3D input → reshape
    input_data = input_data.reshape((1, 5, 1))

    prediction = model.predict(input_data)
    score = float(prediction[0][0])

    if score > 0.5:
        st.error(f"🚨 HIGH RISK of outbreak — score: {score:.3f}")
    else:
        st.success(f"✅ LOW RISK — score: {score:.3f}")
