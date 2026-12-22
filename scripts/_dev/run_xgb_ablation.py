import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error

def run_ablation():
    data_path = os.path.join("data", "daily_combined.csv")
    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["month"] = df["Date"].dt.month
    
    # Sort chronologically by date
    df = df.sort_values("Date").reset_index(drop=True)
    
    cities = sorted(df["City"].unique())
    # One-hot encode City
    city_dummies = pd.get_dummies(df["City"], prefix="city", dtype=float)
    df_encoded = pd.concat([df, city_dummies], axis=1)
    
    # Chronological split: test on last 20% by date (May 15, 2024 onwards)
    split_date = pd.to_datetime("2024-05-15")
    train_mask = df_encoded["Date"] < split_date
    test_mask = df_encoded["Date"] >= split_date
    
    print("=" * 60)
    print("XGBOOST ABLATION EXPERIMENT ON CHRONOLOGICAL SPLIT")
    print(f"Total records: {len(df_encoded)}")
    print(f"Train records (before {split_date.date()}): {train_mask.sum()}")
    print(f"Test records (from {split_date.date()}):     {test_mask.sum()}")
    print("=" * 60)

    y_train = df_encoded.loc[train_mask, "AQI_avg"].values
    y_test = df_encoded.loc[test_mask, "AQI_avg"].values
    
    base_features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'month'] + [f"city_{c}" for c in cities]
    
    # (a) Current data: with CO (including CO zeros)
    cols_a = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'month'] + [f"city_{c}" for c in cities]
    X_train_a = df_encoded.loc[train_mask, cols_a].copy()
    X_test_a = df_encoded.loc[test_mask, cols_a].copy()
    
    model_a = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42, missing=np.nan)
    model_a.fit(X_train_a, y_train)
    preds_a = model_a.predict(X_test_a)
    r2_a = r2_score(y_test, preds_a)
    rmse_a = np.sqrt(mean_squared_error(y_test, preds_a))
    
    # (b) CO zeros set to NaN
    X_train_b = X_train_a.copy()
    X_test_b = X_test_a.copy()
    X_train_b.loc[X_train_b["CO"] == 0, "CO"] = np.nan
    X_test_b.loc[X_test_b["CO"] == 0, "CO"] = np.nan
    
    model_b = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42, missing=np.nan)
    model_b.fit(X_train_b, y_train)
    preds_b = model_b.predict(X_test_b)
    r2_b = r2_score(y_test, preds_b)
    rmse_b = np.sqrt(mean_squared_error(y_test, preds_b))
    
    # (c) CO column dropped
    cols_c = base_features
    X_train_c = df_encoded.loc[train_mask, cols_c].copy()
    X_test_c = df_encoded.loc[test_mask, cols_c].copy()
    
    model_c = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42)
    model_c.fit(X_train_c, y_train)
    preds_c = model_c.predict(X_test_c)
    r2_c = r2_score(y_test, preds_c)
    rmse_c = np.sqrt(mean_squared_error(y_test, preds_c))
    
    print("\nRESULTS TABLE:")
    print(f"| Configuration | Features | Test R² | Test RMSE |")
    print(f"| :--- | :--- | :---: | :---: |")
    print(f"| (a) Current data (CO as-is) | 5 Pollutants (PM2.5, PM10, NO2, SO2, CO) + City + Month | {r2_a:.4f} | {rmse_a:.2f} |")
    print(f"| (b) CO zeros set to NaN    | 5 Pollutants (CO zeros -> NaN) + City + Month          | {r2_b:.4f} | {rmse_b:.2f} |")
    print(f"| (c) CO column dropped      | 4 Pollutants (PM2.5, PM10, NO2, SO2) + City + Month    | {r2_c:.4f} | {rmse_c:.2f} |")
    print("=" * 60)
    
    # Feature importances for model (a) vs model (c)
    importances_a = dict(zip(cols_a[:5], model_a.feature_importances_[:5]))
    print("\nModel (a) Pollutant Feature Importances:")
    for pol, imp in importances_a.items():
        print(f"  {pol:6s}: {imp:.4f} ({imp*100:.1f}%)")

if __name__ == "__main__":
    run_ablation()

