"""
scripts/train_xgb_chronological_4pollutant.py
Retrains XGBoost exclusively on the chronological training split (dates < 2024-05-15)
using 4 criteria pollutants (PM2.5, PM10, NO2, SO2) + City one-hot + Month.
Completely excludes Carbon Monoxide (CO).
Saves model to models/xgb_chronological_4pollutant.pkl.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error

def main():
    print("=" * 80)
    print("TRAINING XGBOOST ON CHRONOLOGICAL TRAIN SET (4 POLLUTANTS + CITY + MONTH)")
    print("=" * 80)

    data_path = "data/daily_combined.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}")

    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["month"] = df["Date"].dt.month
    df = df.sort_values("Date").reset_index(drop=True)

    cities = sorted(df["City"].unique())
    city_dummies = pd.get_dummies(df["City"], prefix="city", dtype=float)
    df_enc = pd.concat([df, city_dummies], axis=1)

    # Chronological Split (Dates < 2024-05-15 is Train, >= 2024-05-15 is Test)
    split_date = pd.to_datetime("2024-05-15")
    train_mask = df_enc["Date"] < split_date
    test_mask = df_enc["Date"] >= split_date

    feature_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'month'] + [f"city_{c}" for c in cities]

    X_train = df_enc.loc[train_mask, feature_cols]
    y_train = df_enc.loc[train_mask, "AQI_avg"].values

    X_test = df_enc.loc[test_mask, feature_cols]
    y_test = df_enc.loc[test_mask, "AQI_avg"].values

    print(f"Total records:      {len(df_enc)}")
    print(f"Training split:     {train_mask.sum()} samples (Dates < 2024-05-15)")
    print(f"Testing split:      {test_mask.sum()} samples (Dates >= 2024-05-15)")
    print(f"Input Features ({len(feature_cols)}): {feature_cols}\n")

    # Train model
    model = xgb.XGBRegressor(
        learning_rate=0.1,
        max_depth=5,
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate on Train and Test
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_r2 = r2_score(y_train, train_preds)
    train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))

    test_r2 = r2_score(y_test, test_preds)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

    print(f"--- MODEL EVALUATION ---")
    print(f"Train R²:   {train_r2:.4f} | Train RMSE: {train_rmse:.2f}")
    print(f"Test R²:    {test_r2:.4f} | Test RMSE:  {test_rmse:.2f}")

    # Feature Importances
    print("\n--- FEATURE IMPORTANCES ---")
    fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for feat, imp in fi.items():
        print(f"  {feat:<25}: {imp * 100:>5.2f}%")

    # Save model
    os.makedirs("models", exist_ok=True)
    out_model_path = os.path.join("models", "xgb_chronological_4pollutant.pkl")
    joblib.dump(model, out_model_path)
    print(f"\nSaved retrained model to: {out_model_path}")

    # Check app.py usage
    print("\n--- APP.PY AUDIT ---")
    with open("app.py", "r", encoding="utf-8") as f:
        app_code = f.read()
    if "xgb_pollutant_model_15city.pkl" in app_code:
        print("ALERT: app.py is currently configured to load 'models/xgb_pollutant_model_15city.pkl' (the old model trained with CO and random splitting).")
    else:
        print("app.py is not loading the old model.")

if __name__ == "__main__":
    main()

