import streamlit as st

st.title("Germany Electricity Load Prediction")

st.write(
    "This app predicts electricity grid load in Germany "
    "using a machine learning model."
)

st.header("Prediction Inputs")

hour = st.slider("Hour of the day", 0, 23, 12)
day_of_week = st.slider("Day of the week (0 = Monday)", 0, 6, 0)
month = st.slider("Month", 1, 12, 1)
is_weekend = st.selectbox("Is it a weekend?", [0, 1])

lag_1 = st.number_input("Load 1 hour ago (MWh)", min_value=0.0)
lag_24 = st.number_input("Load 24 hours ago (MWh)", min_value=0.0)
lag_168 = st.number_input("Load 168 hours ago (MWh)", min_value=0.0)

st.info("Inputs are ready. Prediction functionality will be connected next.")
