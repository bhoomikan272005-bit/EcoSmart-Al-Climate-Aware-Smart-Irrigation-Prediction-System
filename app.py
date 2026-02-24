import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
from datetime import datetime

model = joblib.load("irrigation_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(
    page_title="EcoSmart AI - Smart Irrigation",
    layout="wide"
)

st.title(" EcoSmart AI")
st.subheader("Climate-Aware Smart Irrigation Prediction System")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    soil_moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, value=18.0)
    temperature = st.number_input("Temperature (°C)", 0.0, 50.0, value=36.0)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, value=45.0)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 100.0, value=0.0)

with col2:
    crop_type = st.selectbox(
        "Crop Type",
        ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"]
    )

    soil_type = st.selectbox(
        "Soil Type",
        ["Loamy", "Clay", "Sandy", "Silt"]
    )

    weather = st.selectbox(
        "Weather Forecast",
        ["Cloudy", "Rainy", "Sunny"]
    )

    previous_irrigation = st.number_input(
        "Previous Irrigation (liters)", 0.0, 50.0, value=2.0
    )

st.markdown("---")

if st.button(" Predict Irrigation"):

    input_data = {
        "Soil_Moisture": soil_moisture,
        "Temperature": temperature,
        "Humidity": humidity,
        "Rainfall": rainfall,
        "Crop_Type": crop_type,
        "Soil_Type": soil_type,
        "Weather_Forecast": weather,
        "Previous_Irrigation": previous_irrigation
    }

    input_df = pd.DataFrame([input_data])

    input_df = pd.get_dummies(input_df)

    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader(" Prediction Result")

    if prediction == 1:
        st.success(" Irrigation Required")
    else:
        st.warning(" No Irrigation Needed")

    st.write(f"### Model Confidence: {round(probability*100,2)}%")

    fig, ax = plt.subplots()
    probs = model.predict_proba(input_df)[0]
    ax.bar(["No Irrigation", "Irrigation Required"], probs)
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Probability Distribution")
    st.pyplot(fig)

    st.markdown("---")

    file_path = "irrigation_history.xlsx"

    result_df = pd.DataFrame([input_data])
    result_df["Prediction"] = (
        "Irrigation Required" if prediction == 1 else "No Irrigation Needed"
    )
    result_df["Confidence (%)"] = round(probability*100, 2)
    result_df["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if os.path.exists(file_path):
        existing_df = pd.read_excel(file_path)
        updated_df = pd.concat([existing_df, result_df], ignore_index=True)
    else:
        updated_df = result_df

    updated_df.to_excel(file_path, index=False)

    st.success(" Data saved to irrigation_history.xlsx")

    with open(file_path, "rb") as f:
        st.download_button(
            label=" Download Full History",
            data=f,
            file_name="irrigation_history.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )