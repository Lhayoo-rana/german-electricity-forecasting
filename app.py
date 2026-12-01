import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Germany Electricity Load Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Germany Electricity Load Dashboard ⚡")

st.markdown(
    """
    <p style="font-size:18px; color:gray;">
    Explore electricity consumption patterns in Germany and generate
    grid load predictions using a machine learning model.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

@st.cache_resource
def load_model():
    df = pd.read_csv("data/processed/electricity_featured.csv")

    target = "grid load [MWh] Calculated resolutions"
    features = ["hour", "day_of_week", "month", "is_weekend", "lag_1", "lag_24", "lag_168"]

    X = df[features]
    y = df[target]

    split = int(len(X) * 0.8)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    model.fit(X.iloc[:split], y.iloc[:split])

    return model

model = load_model()
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/electricity_cleaned.csv")
    df["Start date"] = pd.to_datetime(df["Start date"])
    return df

df = load_data()
st.subheader("Grid Load Overview")

col1, col2, col3 = st.columns(3)

average_load = df["grid load [MWh] Calculated resolutions"].mean()
maximum_load = df["grid load [MWh] Calculated resolutions"].max()
minimum_load = df["grid load [MWh] Calculated resolutions"].min()

col1.metric(
    "Average Grid Load",
    f"{average_load:,.0f} MWh"
)

col2.metric(
    "Peak Grid Load",
    f"{maximum_load:,.0f} MWh"
)

col3.metric(
    "Minimum Grid Load",
    f"{minimum_load:,.0f} MWh"
)

st.caption("Statistics calculated from the historical dataset.")
st.divider()

st.subheader("Weekly Electricity Load Pattern")

st.caption(
    "Average electricity load by hour and day of the week "
    "based on historical data."
)

df["hour"] = df["Start date"].dt.hour
df["day_of_week"] = df["Start date"].dt.dayofweek

heatmap_data = df.pivot_table(
    index="day_of_week",
    columns="hour",
    values="grid load [MWh] Calculated resolutions",
    aggfunc="mean"
)

heatmap_data.index = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

fig, ax = plt.subplots(figsize=(14, 5))

im = ax.imshow(
    heatmap_data,
    aspect="auto",
    cmap="YlGnBu"
)

ax.set_xlabel("Hour of Day")
ax.set_ylabel("Day of Week")
ax.set_xticks(range(24))
ax.set_yticks(range(7))
ax.set_yticklabels(heatmap_data.index)

fig.colorbar(im, ax=ax, label="Grid Load (MWh)")

plt.tight_layout()
st.pyplot(fig)

st.divider()

st.header("Electricity Load Distribution by Day")

st.caption(
    "Distribution of electricity grid load across the days of the week."
)

df["day_of_week"] = df["Start date"].dt.dayofweek

df["day"] = df["day_of_week"].map({
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
})

fig, ax = plt.subplots(figsize=(12, 5))

days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

data = [
    df[df["day"] == day]["grid load [MWh] Calculated resolutions"]
    for day in days
]

ax.boxplot(
    data,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    flierprops=dict(
        marker="o",
        markersize=3,
        markerfacecolor="gray",
        alpha=0.4
    )
)

ax.set_xticklabels(days)
ax.set_xlabel("Day of Week")
ax.set_ylabel("Grid Load (MWh)")
ax.set_title("Grid Load Distribution Across the Week")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
st.pyplot(fig)

st.subheader("Historical Load Explorer")

st.caption(
    "Explore daily average electricity load over a selected period."
)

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
    ].copy()

    daily_load = (
        filtered_df.set_index("Start date")[
            "grid load [MWh] Calculated resolutions"
        ].resample("D").mean()
    )

    st.line_chart(
        daily_load,
        height=400
    )

    st.caption(
        f"Displaying {len(daily_load):,} daily averages."
    )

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

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Electricity Load",
        value=f"{prediction:,.2f} MWh"
    )

    average_load = df["grid load [MWh] Calculated resolutions"].mean()
    difference = prediction - average_load

    percentage_difference = (difference / average_load) * 100

    st.subheader("Forecast Result with Context")

    if difference > 0:
        context = (
            f"The predicted electricity load is **{difference:,.2f} MWh "
            f"({percentage_difference:+.2f}%) above** the historical average."
        )
    elif difference < 0:
        context = (
            f"The predicted electricity load is **{abs(difference):,.2f} MWh "
            f"({percentage_difference:+.2f}%) below** the historical average."
        )
    else:
        context = "The predicted electricity load is equal to the historical average."

    st.markdown(context)

    st.subheader("How the Prediction Was Generated")

    st.markdown(
        f"""
        The model generated this prediction using the selected time information
        (hour, day, month and weekend status), together with recent electricity
        load values from 1 hour, 24 hours and 168 hours ago.

        The predicted load is **{prediction:,.2f} MWh**. It is
        **{percentage_difference:+.2f}%** relative to the historical average
        load of **{average_load:,.2f} MWh**.

        These inputs help the Random Forest model identify patterns in the
        historical data and estimate electricity grid load.
        """
    )

    col1, col2 = st.columns(2)

    col1.metric("Historical Average", f"{average_load:,.0f} MWh")
    col2.metric("Difference from Average", f"{difference:+,.0f} MWh")

    st.caption(
        "The prediction is compared with the average grid load "
        "in the historical dataset."
    )
    
    percentage_difference = (difference / average_load) * 100

    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.linspace(0, 10, 200)

    predicted_wave = prediction + (prediction * 0.08) * np.sin(x)
    average_wave = average_load + (average_load * 0.08) * np.sin(x + 1)

    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    ax.plot(x, predicted_wave, color="#16A085", linewidth=2.5, label="Predicted Load")
    ax.fill_between(x, predicted_wave, color="#16A085", alpha=0.35)

    ax.plot(x, average_wave, color="#E69F00", linewidth=2.5, label="Historical Average")
    ax.fill_between(x, average_wave, color="#E69F00", alpha=0.30)

    ax.set_title(
        f"Predicted Load vs Historical Average ({percentage_difference:+.2f}%)",
        color="white"
    )

    ax.set_ylabel("Grid Load (MWh)", color="white")
    ax.set_xticks([])
    ax.tick_params(colors="white")

    ax.legend(facecolor="#111827", labelcolor="white")
    ax.grid(alpha=0.15, color="white")

    for spine in ax.spines.values():
        spine.set_color("#374151")

    plt.tight_layout()
    st.pyplot(fig)
    st.caption(
    "Illustrative visualization comparing the predicted load with "
    "the historical average. The waves do not represent actual "
    "hour-by-hour forecast values."
)
    
else:
    st.info(
        "Adjust the prediction inputs in the sidebar and click "
        "'Predict Electricity Load' to generate a forecast."
    )
