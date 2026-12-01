import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("data/processed/electricity_featured.csv")

target = "grid load [MWh] Calculated resolutions"
features = ["hour", "day_of_week", "month", "is_weekend", "lag_1", "lag_24", "lag_168"]

X = df[features]
y = df[target]

split = int(len(X) * 0.8)

X_train = X.iloc[:split]
y_train = y.iloc[:split]

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "models/random_forest_model.pkl")

print("Model saved successfully!")
