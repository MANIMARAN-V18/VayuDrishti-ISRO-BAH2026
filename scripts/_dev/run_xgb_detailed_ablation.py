import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import calculate_cpcb_subindex_aqi

def get_subindex(p_name, val):
    if val is None or np.isnan(val) or val < 0: return None
    val = float(val)
    if p_name == "PM2.5":
        if val <= 30: return val * (50.0 / 30.0)
        elif val <= 60: return 50.0 + (val - 30.0) * (50.0 / 30.0)
        elif val <= 90: return 100.0 + (val - 60.0) * (100.0 / 30.0)
        elif val <= 120: return 200.0 + (val - 90.0) * (100.0 / 30.0)
        elif val <= 250: return 300.0 + (val - 120.0) * (100.0 / 130.0)
        else: return 400.0 + (val - 250.0) * (100.0 / 130.0)
    elif p_name == "PM10":
        if val <= 50: return val * (50.0 / 50.0)
        elif val <= 100: return 50.0 + (val - 50.0) * (50.0 / 50.0)
        elif val <= 250: return 100.0 + (val - 100.0) * (100.0 / 150.0)
        elif val <= 350: return 200.0 + (val - 250.0) * (100.0 / 100.0)
        elif val <= 430: return 300.0 + (val - 350.0) * (100.0 / 80.0)
        else: return 400.0 + (val - 430.0) * (100.0 / 70.0)
    elif p_name == "NO2":
        if val <= 40: return val * (50.0 / 40.0)
        elif val <= 80: return 50.0 + (val - 40.0) * (50.0 / 40.0)
        elif val <= 180: return 100.0 + (val - 80.0) * (100.0 / 100.0)
        elif val <= 280: return 200.0 + (val - 180.0) * (100.0 / 100.0)
        elif val <= 400: return 300.0 + (val - 280.0) * (100.0 / 120.0)
        else: return 400.0 + (val - 400.0) * (100.0 / 1000.0)
    elif p_name == "SO2":
        if val <= 40: return val * (50.0 / 40.0)
        elif val <= 80: return 50.0 + (val - 40.0) * (50.0 / 40.0)
        elif val <= 380: return 100.0 + (val - 80.0) * (100.0 / 300.0)
        elif val <= 800: return 200.0 + (val - 380.0) * (100.0 / 420.0)
        elif val <= 1600: return 300.0 + (val - 800.0) * (100.0 / 800.0)
        else: return 400.0 + (val - 1600.0) * (100.0 / 400.0)
    return None

def run_detailed_ablation():
    df = pd.read_csv("data/daily_combined.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["month"] = df["Date"].dt.month
    df = df.sort_values("Date").reset_index(drop=True)
    
    cities = sorted(df["City"].unique())
    city_dummies = pd.get_dummies(df["City"], prefix="city", dtype=float)
    df_enc = pd.concat([df, city_dummies], axis=1)
    
    # Chronological Split: 2024-05-15
    split_date = pd.to_datetime("2024-05-15")
    train_mask = df_enc["Date"] < split_date
    test_mask = df_enc["Date"] >= split_date
    
    print("=" * 80)
    print("XGBOOST DETAILED ABLATION ON CHRONOLOGICAL SPLIT")
    print(f"Total dataset:  {len(df_enc)} daily records across 15 cities")
    print(f"Training split: {train_mask.sum()} records (before {split_date.date()})")
    print(f"Testing split:  {test_mask.sum()} records (from {split_date.date()} onwards)")
    print("=" * 80)
    
    y_train = df_enc.loc[train_mask, "AQI_avg"].values
    y_test = df_enc.loc[test_mask, "AQI_avg"].values
    
    df_test = df.loc[test_mask].copy()
    
    # -------------------------------------------------------------
    # (a) FORMULA BASELINE (Deterministic CPCB Sub-Index Inversion)
    # -------------------------------------------------------------
    formula_preds = []
    valid_mask = []
    
    for idx, row in df_test.iterrows():
        calc_val = calculate_cpcb_subindex_aqi(
            pm25=row["PM2.5"] if pd.notna(row["PM2.5"]) else None,
            pm10=row["PM10"] if pd.notna(row["PM10"]) else None,
            no2=row["NO2"] if pd.notna(row["NO2"]) else None,
            so2=row["SO2"] if pd.notna(row["SO2"]) else None
        )
        if calc_val is not None and not np.isnan(calc_val):
            formula_preds.append(float(calc_val))
            valid_mask.append(True)
        else:
            # If criteria pollutants rule (<3 pollutants or no PM) not met,
            # calculate max subindex of whatever PM or pollutant is available
            sub25 = get_subindex("PM2.5", row["PM2.5"]) if pd.notna(row["PM2.5"]) else None
            sub10 = get_subindex("PM10", row["PM10"]) if pd.notna(row["PM10"]) else None
            sub_no2 = get_subindex("NO2", row["NO2"]) if pd.notna(row["NO2"]) else None
            sub_so2 = get_subindex("SO2", row["SO2"]) if pd.notna(row["SO2"]) else None
            valid_subs = [s for s in [sub25, sub10, sub_no2, sub_so2] if s is not None]
            if valid_subs:
                formula_preds.append(float(round(max(valid_subs))))
            else:
                formula_preds.append(float(np.nanmedian(y_train)))
            valid_mask.append(False)
            
    formula_preds = np.array(formula_preds)
    r2_formula = r2_score(y_test, formula_preds)
    rmse_formula = np.sqrt(mean_squared_error(y_test, formula_preds))
    
    # -------------------------------------------------------------
    # (b) 4 POLLUTANTS WITHOUT CO (Features: PM2.5, PM10, NO2, SO2, Month, City)
    # -------------------------------------------------------------
    cols_b = ['PM2.5', 'PM10', 'NO2', 'SO2', 'month'] + [f"city_{c}" for c in cities]
    X_train_b = df_enc.loc[train_mask, cols_b]
    X_test_b = df_enc.loc[test_mask, cols_b]
    
    model_b = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42)
    model_b.fit(X_train_b, y_train)
    preds_b = model_b.predict(X_test_b)
    r2_b = r2_score(y_test, preds_b)
    rmse_b = np.sqrt(mean_squared_error(y_test, preds_b))
    
    # -------------------------------------------------------------
    # (c) 4 POLLUTANTS WITHOUT CITY AND MONTH (Features: PM2.5, PM10, NO2, SO2 only)
    # -------------------------------------------------------------
    cols_c = ['PM2.5', 'PM10', 'NO2', 'SO2']
    X_train_c = df_enc.loc[train_mask, cols_c]
    X_test_c = df_enc.loc[test_mask, cols_c]
    
    model_c = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42)
    model_c.fit(X_train_c, y_train)
    preds_c = model_c.predict(X_test_c)
    r2_c = r2_score(y_test, preds_c)
    rmse_c = np.sqrt(mean_squared_error(y_test, preds_c))
    
    print("\nEMPIRICAL RESULTS COMPARISON:")
    print(f"| Model / Configuration | Features Ingested | Test R² | Test RMSE |")
    print(f"| :--- | :--- | :---: | :---: |")
    print(f"| (a) Formula Baseline | Deterministic CPCB Sub-Index Rules (No ML) | {r2_formula:.4f} | {rmse_formula:.2f} |")
    print(f"| (b) 4 Pollutants without CO | PM2.5, PM10, NO2, SO2 + Month + City dummies (20 features) | {r2_b:.4f} | {rmse_b:.2f} |")
    print(f"| (c) 4 Pollutants without City & Month | PM2.5, PM10, NO2, SO2 only (Pure chemical features, 4 features) | {r2_c:.4f} | {rmse_c:.2f} |")
    print("=" * 80)

if __name__ == "__main__":
    run_detailed_ablation()
