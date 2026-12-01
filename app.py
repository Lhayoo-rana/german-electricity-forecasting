import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Germany Electricity Load Forecast",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Germany Electricity Load Forecast")
st.write(
    "Explore electricity load patterns and estimate grid load "
    "using a machine learning model."
)

model = joblib.load("models/random_forest_model.pkl")
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/electricity_cleaned.csv")
    df["Start date"] = pd.to_datetime(df["Start date"])
    return df

df = load_data()
col1, col2, col3 = st.columns(3)

col1.metric("Average Load", f"{df['grid load [MWh] Calculated resolutions'].mean():,.2f} MWh")

col2.metric("Maximum Load", f"{df['grid load [MWh] Calculated resolutions'].max():,.2f} MWh")

col3.metric("Minimum Load", f"{df['grid load [MWh] Calculated resolutions'].min():,.2f} MWh")

st.header("Average Electricity Load Throughout the Day")

df["hour"] = df["Start date"].dt.hour

hourly_load = df.groupby("hour")[
    "grid load [MWh] Calculated resolutions"
].mean()

st.line_chart(hourly_load)

st.header("Average Electricity Load by Day")

import altair as alt

df["day_of_week"] = df["Start date"].dt.dayofweek

daily_load = df.groupby("day_of_week", as_index=False)[
    "grid load [MWh] Calculated resolutions"
].mean()

daily_load["day"] = daily_load["day_of_week"].map({
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
})

chart = alt.Chart(daily_load).mark_bar().encode(
    x=alt.X("grid load [MWh] Calculated resolutions:Q", title="Average Load (MWh)"),
    y=alt.Y("day:N", sort=None, title="Day of Week"),
    tooltip=["day", "grid load [MWh] Calculated resolutions"]
)

st.altair_chart(chart, use_container_width=True)

st.header("Historical Electricity Load")

start_date = df["Start date"].min().date()
end_date = df["Start date"].max().date()

selected_dates = st.date_input(
    "Select date range",
    value=(start_date, end_date),
    min_value=start_date,
    max_value=end_date
)

if len(selected_dates) == 2:
    filtered_df = df[
        (df["Start date"].dt.date >= selected_dates[0]) &
        (df["Start date"].dt.date <= selected_dates[1])
    ]

    st.line_chart(
        filtered_df.set_index("Start date")[
            "grid load [MWh] Calculated resolutions"
        ]
    )

st.sidebar.header("Prediction Inputs")

hour = st.sidebar.slider("Hour of the day", 0, 23, 12)
day_of_week = st.sidebar.slider("Day of the week (0 = Monday)", 0, 6, 0)
month = st.sidebar.slider("Month", 1, 12, 1)
is_weekend = st.sidebar.selectbox("Is it a weekend?", [0, 1])

lag_1 = st.sidebar.number_input(
    "Electricity load 1 hour ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded one hour before the prediction time."
)

lag_24 = st.sidebar.number_input(
    "Electricity load 24 hours ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded at the same hour on the previous day."
)

lag_168 = st.sidebar.number_input(
    "Electricity load 168 hours ago (MWh)",
    min_value=0.0,
    help="Electricity load recorded at the same hour one week earlier."
)

st.sidebar.markdown("---")

if st.sidebar.button("Predict Electricity Load"):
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
else:
    st.info(
        "Adjust the prediction inputs in the sidebar and click "
        "'Predict Electricity Load' to generate a forecast."
    )
