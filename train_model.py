
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ==========================================================
# PRICEPULSE - DEMAND FORECASTING MODEL TRAINING
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "product_daily_features.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== PRICEPULSE MODEL TRAINING ==========\n")

# ==========================================================
# 1. LOAD DATA
# ==========================================================

print("Loading feature dataset...")

df = pd.read_csv(
    DATA_FILE,
    low_memory=False,
    parse_dates=["Date"],
    dtype={
        "StockCode": "string",
        "Country": "string"
    }
)

df = df.sort_values("Date").reset_index(drop=True)

print(f"Dataset records: {len(df):,}")

# ==========================================================
# 2. SELECT FEATURES
# ==========================================================


FEATURES = [
    "ProductCode",
    "CountryCode",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Quarter",
    "DemandLag1",
    "DemandLag7",
    "DemandLag14",
    "DemandRolling7",
    "DemandRolling30",
    "PreviousPrice"
]


TARGET = "DailyDemand"

# Initial lag values are unavailable.
# Keep only rows with complete model inputs.
model_data = df[FEATURES + [TARGET, "Date"]].copy()

model_data = model_data.replace(
    [np.inf, -np.inf],
    np.nan
)

model_data = model_data.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)

print(f"Usable model records: {len(model_data):,}")

# ==========================================================
# 3. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================================

print("\nCreating chronological train/test split...")

unique_dates = np.sort(
    model_data["Date"].unique()
)

split_position = int(len(unique_dates) * 0.80)

split_date = unique_dates[split_position]

train_data = model_data[
    model_data["Date"] < split_date
].copy()

test_data = model_data[
    model_data["Date"] >= split_date
].copy()

X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")
print(f"Split date: {pd.Timestamp(split_date).date()}")

# ==========================================================
# 4. DEFINE EVALUATION FUNCTION
# ==========================================================

def evaluate_model(name, model, X, y, training_time):

    start = time.perf_counter()

    predictions = model.predict(X)

    inference_time = time.perf_counter() - start

    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y, predictions)

    rmse = np.sqrt(
        mean_squared_error(y, predictions)
    )

    r2 = r2_score(y, predictions)

    print(f"\n{name} RESULTS")
    print("-" * 45)
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Prediction time: {inference_time:.2f} seconds")

    return {
        "model_name": name,
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "training_time_seconds": float(training_time),
        "test_prediction_time_seconds": float(inference_time)
    }

# ==========================================================
# 5. TRAIN RANDOM FOREST
# ==========================================================

print("\nTraining Random Forest Regressor...")

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=16,
    min_samples_leaf=2,
    max_features=0.8,
    n_jobs=-1,
    random_state=42
)

start = time.perf_counter()

rf_model.fit(X_train, y_train)

rf_training_time = time.perf_counter() - start

rf_results = evaluate_model(
    "Random Forest",
    rf_model,
    X_test,
    y_test,
    rf_training_time
)

joblib.dump(
    rf_model,
    MODEL_DIR / "random_forest_model.pkl",
    compress=3
)

print("Random Forest model saved.")

# ==========================================================
# 6. TRAIN XGBOOST
# ==========================================================

print("\nTraining XGBoost Regressor...")

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="mae",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

start = time.perf_counter()

xgb_model.fit(X_train, y_train)

xgb_training_time = time.perf_counter() - start

xgb_results = evaluate_model(
    "XGBoost",
    xgb_model,
    X_test,
    y_test,
    xgb_training_time
)

joblib.dump(
    xgb_model,
    MODEL_DIR / "xgboost_model.pkl",
    compress=3
)

print("XGBoost model saved.")

# ==========================================================
# 7. SELECT BEST MODEL BY TEST MAE
# ==========================================================

results = [rf_results, xgb_results]

best_result = min(
    results,
    key=lambda result: result["MAE"]
)

best_model_name = best_result["model_name"]

best_model = (
    rf_model
    if best_model_name == "Random Forest"
    else xgb_model
)

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl",
    compress=3
)

# ==========================================================
# 8. SAVE METRICS AND CONFIGURATION
# ==========================================================

metrics = {
    "target": TARGET,
    "features": FEATURES,
    "split_date": str(pd.Timestamp(split_date).date()),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "results": results,
    "best_model": best_model_name,
    "best_model_mae": best_result["MAE"]
}

with open(
    MODEL_DIR / "model_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

print("\n========== TRAINING SUMMARY ==========")

print(f"Best model: {best_model_name}")
print(f"Best test MAE: {best_result['MAE']:.4f}")

print("\nSaved files:")
print("- models/random_forest_model.pkl")
print("- models/xgboost_model.pkl")
print("- models/best_model.pkl")
print("- models/model_metrics.json")

print("\nMODEL TRAINING COMPLETED!")
