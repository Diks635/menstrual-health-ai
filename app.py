
import streamlit as st
import pandas as pd
import joblib

# =====================================
# LOAD MODELS
# =====================================

condition_model = joblib.load("models/condition_model.pkl")

period_model = joblib.load("models/period_model.pkl")

label_encoder = joblib.load("models/label_encoder.pkl")

# =====================================
# TITLE
# =====================================

st.title("Menstrual Health Prediction System")

st.write("AI-based prediction of menstrual health conditions")

# =====================================
# USER INPUTS
# =====================================

cycle_length = st.number_input("Cycle Length", 20, 45, 28)

period_start_gap = st.number_input("Period Start Gap", 20, 45, 28)

period_duration = st.number_input("Period Duration", 2, 10, 5)

pain_level = st.slider("Pain Level", 0, 10, 3)

mood = st.selectbox(
    "Mood",
    ["Low", "Medium", "High"]
)

flow_level = st.selectbox(
    "Flow Level",
    ["Low", "Normal", "High"]
)

fatigue = st.selectbox(
    "Fatigue",
    ["Low", "Medium", "High"]
)

irregular_cycle = st.selectbox(
    "Irregular Cycle",
    ["No", "Yes"]
)

bmi = st.number_input("BMI", 15, 40, 22)

hormonal_level = st.selectbox(
    "Hormonal Level",
    ["Normal", "High"]
)

sleep_hours = st.number_input("Sleep Hours", 3, 12, 8)

stress = st.selectbox(
    "Stress",
    ["Low", "Medium", "High"]
)

diet_quality = st.selectbox(
    "Diet Quality",
    ["Low", "Medium", "High"]
)

# =====================================
# MANUAL ENCODING
# =====================================

mood_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

flow_map = {
    "Low": 0,
    "Normal": 1,
    "High": 2
}

fatigue_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

irregular_map = {
    "No": 0,
    "Yes": 1
}

hormonal_map = {
    "Normal": 0,
    "High": 1
}

stress_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

# diet quality encoding

diet_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

# =====================================
# CREATE INPUT DATAFRAME
# =====================================

input_data = pd.DataFrame([[
    cycle_length,
    period_start_gap,
    period_duration,
    pain_level,
    mood_map[mood],
    flow_map[flow_level],
    fatigue_map[fatigue],
    irregular_map[irregular_cycle],
    bmi,
    hormonal_map[hormonal_level],
    sleep_hours,
    stress_map[stress],
    diet_map[diet_quality]
]], columns=[
    "Cycle_Length",
    "Period_Start_Gap",
    "Period_Duration",
    "Pain_Level",
    "Mood",
    "Flow_Level",
    "Fatigue",
    "Irregular_Cycle",
    "BMI",
    "Hormonal_Level",
    "Sleep_Hours",
    "Stress",
    "Diet_Quality"
])

# =====================================
# PREDICT BUTTON
# =====================================

if st.button("Predict"):

    # =============================
    # CONDITION PREDICTION
    # =============================

    prediction = condition_model.predict(input_data)

    decoded_prediction = label_encoder.inverse_transform(prediction)

    probabilities = condition_model.predict_proba(input_data)

    probability = probabilities.max() * 100

    st.subheader("Predicted Condition")

    st.success(decoded_prediction[0])

    st.subheader("Prediction Confidence")

    st.write(f"{probability:.2f}%")

    # =============================
    # NEXT PERIOD PREDICTION
    # =============================

    next_period = period_model.predict(input_data)

    st.subheader("Predicted Next Period Days")

    st.info(f"{next_period[0]:.1f} days")

    # =============================
    # BASIC HEALTH INSIGHTS
    # =============================

    st.subheader("Health Insights")

    if bmi > 28:
        st.warning("High BMI may contribute to hormonal imbalance.")

    if stress == "High":
        st.warning("High stress may affect menstrual regularity.")

    if sleep_hours < 6:
        st.warning("Low sleep duration may influence menstrual health.")

    if pain_level >= 8:
        st.warning("Severe pain detected.")
