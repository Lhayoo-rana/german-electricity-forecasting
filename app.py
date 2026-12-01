import streamlit as st
import pandas as pd
import joblib

st.header("Prediction Inputs")

st.caption(
    "Enter the time-related information and recent electricity "
    "load values to estimate Germany's grid load."
)

st.write(
    "This app predicts electricity grid load in Germany "
    "using a machine learning model."
)

model = joblib.load("models/random_forest_model.pkl")

st.header("Prediction Inputs")

hour = st.slider("Hour of the day", 0, 23, 12)
day_of_week = st.slider("Day of the week (0 = Monday)", 0, 6, 0)
month = st.slider("Month", 1, 12, 1)
is_weekend = st.selectbox("Is it a weekend?", [0, 1])

lag_1 = st.number_input(
    "Electricity load 1 hour ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded one hour before the prediction time."
)

lag_24 = st.number_input(
    "Electricity load 24 hours ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded at the same hour on the previous day."
)

lag_168 = st.number_input(
    "Electricity load 168 hours ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded at the same hour one week earlier."
)

if st.button("Predict Electricity Load"):
    input_data = pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "lag_1": lag_1,
        "lag_24": lag_24,
        "lag_168": lag_168
    }])

    prediction = model.predict(input_data)[0]
    
    st.metric(
        label="Predicted Electricity Load",
        value=f"{prediction:,.2f} MWh"
    )

    st.caption(
        "This is the model's estimated electricity grid load "
        "based on the inputs provided."
    )
