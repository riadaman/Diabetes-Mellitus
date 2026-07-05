from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

DATASET_FILE = "diabetes_cgm_training_dataset.csv"
OUTPUT_DIR = Path("training_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def risk_label(glucose_value: float) -> str:
    """Convert glucose value into diabetes risk class."""
    if glucose_value < 70:
        return "LOW"
    if glucose_value > 180:
        return "HIGH"
    return "NORMAL"


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    
    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values(["patient_id", "timestamp"])

    data["hour"] = data["timestamp"].dt.hour
    data["minute"] = data["timestamp"].dt.minute
    data["day_of_week"] = data["timestamp"].dt.dayofweek

    # Lag features: previous glucose readings
    for lag in [1, 2, 3, 6, 12]:
        data[f"glucose_lag_{lag}"] = data.groupby("patient_id")["glucose_mg_dl"].shift(lag)

    # Rolling statistics
    data["glucose_roll_mean_3"] = (
        data.groupby("patient_id")["glucose_mg_dl"]
        .rolling(window=3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    data["glucose_roll_mean_6"] = (
        data.groupby("patient_id")["glucose_mg_dl"]
        .rolling(window=6)
        .mean()
        .reset_index(level=0, drop=True)
    )

    data["glucose_roll_std_6"] = (
        data.groupby("patient_id")["glucose_mg_dl"]
        .rolling(window=6)
        .std()
        .reset_index(level=0, drop=True)
    )

    # Context windows
    data["carbs_last_30min"] = (
        data.groupby("patient_id")["carbs_g"]
        .rolling(window=6)
        .sum()
        .reset_index(level=0, drop=True)
    )

    data["insulin_last_60min"] = (
        data.groupby("patient_id")["insulin_units"]
        .rolling(window=12)
        .sum()
        .reset_index(level=0, drop=True)
    )

    data["activity_last_60min"] = (
        data.groupby("patient_id")["activity_min"]
        .rolling(window=12)
        .sum()
        .reset_index(level=0, drop=True)
    )

    return data.dropna().reset_index(drop=True)


def train_model():
    dataset_path = Path(DATASET_FILE)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_FILE}. "
            "Keep the CSV file in the same folder as this Python script."
        )

    df = pd.read_csv(dataset_path)
    df = create_features(df)

    feature_cols = [
        "glucose_mg_dl",
        "carbs_g",
        "meal_flag",
        "insulin_units",
        "activity_min",
        "heart_rate_bpm",
        "stress_level_0_10",
        "sleep_flag",
        "hour",
        "minute",
        "day_of_week",
        "glucose_lag_1",
        "glucose_lag_2",
        "glucose_lag_3",
        "glucose_lag_6",
        "glucose_lag_12",
        "glucose_roll_mean_3",
        "glucose_roll_mean_6",
        "glucose_roll_std_6",
        "carbs_last_30min",
        "insulin_last_60min",
        "activity_last_60min",
    ]

    X = df[feature_cols]
    y = df["target_glucose_30min"]

    # Time-based split: first 75% training, last 25% testing.
    # This is better than random split for time-series forecasting.
    split_index = int(len(df) * 0.75)
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    test_df = df.iloc[split_index:].copy()

    model = RandomForestRegressor(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mard = np.mean(np.abs((y_test.values - y_pred) / y_test.values)) * 100

    actual_risk = y_test.apply(risk_label)
    predicted_risk = pd.Series(y_pred).apply(risk_label)

    print("\n========== TRAINING SUMMARY ==========")
    print(f"Dataset rows after feature engineering: {len(df)}")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Number of features: {len(feature_cols)}")

    print("\n========== 30-MINUTE FORECAST PERFORMANCE ==========")
    print(f"MAE  : {mae:.2f} mg/dL")
    print(f"RMSE : {rmse:.2f} mg/dL")
    print(f"MARD : {mard:.2f}%")

    print("\n========== RISK CLASS CONFUSION MATRIX ==========")
    print("Labels: LOW, NORMAL, HIGH")
    print(confusion_matrix(actual_risk, predicted_risk, labels=["LOW", "NORMAL", "HIGH"]))

    print("\n========== RISK CLASSIFICATION REPORT ==========")
    print(classification_report(actual_risk, predicted_risk, labels=["LOW", "NORMAL", "HIGH"]))

    # Save model and predictions
    joblib.dump(model, OUTPUT_DIR / "glucose_prediction_random_forest_model.pkl")
    test_df["predicted_glucose_30min"] = np.round(y_pred, 1)
    test_df["predicted_risk_30min"] = test_df["predicted_glucose_30min"].apply(risk_label)
    test_df.to_csv(OUTPUT_DIR / "glucose_prediction_test_results.csv", index=False)

    # Plot actual vs predicted glucose trace
    plot_data = test_df.head(300).copy()
    plt.figure(figsize=(12, 5))
    plt.plot(plot_data["timestamp"], plot_data["target_glucose_30min"], label="Actual future glucose")
    plt.plot(plot_data["timestamp"], plot_data["predicted_glucose_30min"], label="Predicted future glucose")
    plt.axhline(70, linestyle="--", label="Low threshold = 70 mg/dL")
    plt.axhline(180, linestyle="--", label="High threshold = 180 mg/dL")
    plt.title("30-Minute Ahead Glucose Forecast")
    plt.xlabel("Timestamp")
    plt.ylabel("Glucose (mg/dL)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "forecast_trace.png", dpi=200)
    plt.close()

    # Plot actual vs predicted scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.35)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    plt.title("Actual vs Predicted Glucose")
    plt.xlabel("Actual glucose 30 min ahead (mg/dL)")
    plt.ylabel("Predicted glucose 30 min ahead (mg/dL)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=200)
    plt.close()

    # Example real-time decision output
    last_row = X_test.tail(1)
    current_glucose = float(test_df.tail(1)["glucose_mg_dl"].iloc[0])
    predicted_glucose = float(model.predict(last_row)[0])
    predicted_label = risk_label(predicted_glucose)

    if predicted_label == "LOW":
        message = "Early low-glucose risk. Follow the clinician-approved diabetes action plan."
    elif predicted_label == "HIGH":
        message = "Early high-glucose risk. Review meal, medication, hydration, and clinician guidance."
    else:
        message = "Glucose is predicted to remain in the normal range."

    print("\n========== EXAMPLE REAL-TIME DECISION ==========")
    print(f"Current glucose: {current_glucose:.1f} mg/dL")
    print(f"Predicted glucose in 30 minutes: {predicted_glucose:.1f} mg/dL")
    print(f"Risk label: {predicted_label}")
    print(f"System message: {message}")

    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / 'glucose_prediction_random_forest_model.pkl'}")
    print(f"- {OUTPUT_DIR / 'glucose_prediction_test_results.csv'}")
    print(f"- {OUTPUT_DIR / 'forecast_trace.png'}")
    print(f"- {OUTPUT_DIR / 'actual_vs_predicted.png'}")


if __name__ == "__main__":
    train_model()
