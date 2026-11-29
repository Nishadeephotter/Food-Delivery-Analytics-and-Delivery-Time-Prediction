"""
Food Delivery Delivery-Time Prediction
Run from project root: python src/train_model.py
The dataset is simulated for portfolio/learning purposes.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "food_delivery_orders_cleaned.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError("Cleaned dataset not found. Run `python src/data_cleaning.py` first.")
df = pd.read_csv(DATA_PATH)

# Target: delivery_time_min. Exclude post-delivery information and identifiers.
target = "delivery_time_min"
features = [
    "order_hour", "city", "cuisine", "order_value_inr", "discount_pct",
    "payment_method", "distance_km", "traffic_level", "weather",
    "prep_time_min", "partner_experience_months", "is_weekend", "is_peak_hour"
]
X = df[features]
y = df[target]

categorical = ["city", "cuisine", "payment_method", "traffic_level", "weather"]
numeric = [c for c in features if c not in categorical]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=250, max_depth=14, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=180, learning_rate=0.05, max_depth=3,
        random_state=42
    )
}

results = []
best_name, best_pipeline, best_mae = None, None, float("inf")

for name, model in models.items():
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    results.append({"Model": name, "MAE_min": mae, "RMSE_min": rmse, "R2": r2})
    print(f"{name}: MAE={mae:.2f} min | RMSE={rmse:.2f} min | R2={r2:.3f}")
    if mae < best_mae:
        best_name, best_pipeline, best_mae = name, pipeline, mae

pd.DataFrame(results).sort_values("MAE_min").to_csv(
    OUTPUT_DIR / "model_comparison.csv", index=False
)
joblib.dump(best_pipeline, OUTPUT_DIR / "best_delivery_time_model.joblib")
print(f"\nBest model by MAE: {best_name}")
print("Saved model and model_comparison.csv in outputs/")