"""
scripts/run_xgb_three_ways.py
Runs the XGBoost chronological split (train < 2024-05-15, test >= 2024-05-15) three ways:
1. Only the 10 verified cities
2. Only the 5 expansion cities
3. All 15 cities
Also calculates formula-baseline R2 and RMSE for each group.
"""

import os
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cpcb_live_api import calculate_cpcb_subindex_aqi

VERIFIED_10_CITIES = [
    'Ahmedabad', 'Bengaluru', 'Chennai', 'Delhi', 'Hyderabad',
    'Kolkata', 'Lucknow', 'Mumbai', 'Patna', 'Puducherry'
]

EXPANSION_5_CITIES = [
    'Guwahati', 'Thiruvananthapuram', 'Dehradun', 'Jodhpur', 'Raipur'
]

ALL_15_CITIES = sorted(VERIFIED_10_CITIES + EXPANSION_5_CITIES)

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

def compute_formula_predictions(df_test, default_fallback):
    preds = []
    for _, row in df_test.iterrows():
        calc_val = calculate_cpcb_subindex_aqi(
            pm25=row["PM2.5"] if pd.notna(row["PM2.5"]) else None,
            pm10=row["PM10"] if pd.notna(row["PM10"]) else None,
            no2=row["NO2"] if pd.notna(row["NO2"]) else None,
            so2=row["SO2"] if pd.notna(row["SO2"]) else None
        )
        if calc_val is not None and not np.isnan(calc_val):
            preds.append(float(calc_val))
        else:
            sub25 = get_subindex("PM2.5", row["PM2.5"]) if pd.notna(row["PM2.5"]) else None
            sub10 = get_subindex("PM10", row["PM10"]) if pd.notna(row["PM10"]) else None
            sub_no2 = get_subindex("NO2", row["NO2"]) if pd.notna(row["NO2"]) else None
            sub_so2 = get_subindex("SO2", row["SO2"]) if pd.notna(row["SO2"]) else None
            valid_subs = [s for s in [sub25, sub10, sub_no2, sub_so2] if s is not None]
            if valid_subs:
                preds.append(float(round(max(valid_subs))))
            else:
                preds.append(float(default_fallback))
    return np.array(preds)

def evaluate_cohort(cohort_name, city_list, df_master, split_date=pd.to_datetime("2024-05-15")):
    df_c = df_master[df_master["City"].isin(city_list)].copy()
    df_c = df_c.sort_values("Date").reset_index(drop=True)
    
    # One-hot encode cities in this cohort
    cities_in_cohort = sorted(city_list)
    for c in cities_in_cohort:
        df_c[f"city_{c}"] = (df_c["City"] == c).astype(float)
        
    train_mask = df_c["Date"] < split_date
    test_mask = df_c["Date"] >= split_date
    
    n_train = train_mask.sum()
    n_test = test_mask.sum()
    y_train = df_c.loc[train_mask, "AQI_avg"].values
    y_test = df_c.loc[test_mask, "AQI_avg"].values
    
    # 1. Formula baseline
    fallback_median = np.nanmedian(y_train)
    formula_preds = compute_formula_predictions(df_c.loc[test_mask], fallback_median)
    r2_formula = r2_score(y_test, formula_preds)
    rmse_formula = np.sqrt(mean_squared_error(y_test, formula_preds))
    
    # 2. XGBoost with 4 pollutants + month + city dummies
    feature_cols_full = ["PM2.5", "PM10", "NO2", "SO2", "month"] + [f"city_{c}" for c in cities_in_cohort]
    X_train_full = df_c.loc[train_mask, feature_cols_full]
    X_test_full = df_c.loc[test_mask, feature_cols_full]
    
    xgb_full = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42)
    xgb_full.fit(X_train_full, y_train)
    preds_full = xgb_full.predict(X_test_full)
    r2_full = r2_score(y_test, preds_full)
    rmse_full = np.sqrt(mean_squared_error(y_test, preds_full))
    
    # 3. XGBoost with 4 pollutants only (no city, no month)
    feature_cols_chem = ["PM2.5", "PM10", "NO2", "SO2"]
    X_train_chem = df_c.loc[train_mask, feature_cols_chem]
    X_test_chem = df_c.loc[test_mask, feature_cols_chem]
    
    xgb_chem = xgb.XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=100, random_state=42)
    xgb_chem.fit(X_train_chem, y_train)
    preds_chem = xgb_chem.predict(X_test_chem)
    r2_chem = r2_score(y_test, preds_chem)
    rmse_chem = np.sqrt(mean_squared_error(y_test, preds_chem))
    
    return {
        "cohort": cohort_name,
        "n_cities": len(city_list),
        "total_records": len(df_c),
        "n_train": n_train,
        "n_test": n_test,
        "y_test_mean": np.mean(y_test),
        "y_test_std": np.std(y_test),
        "formula_r2": r2_formula,
        "formula_rmse": rmse_formula,
        "xgb_full_r2": r2_full,
        "xgb_full_rmse": rmse_full,
        "xgb_chem_r2": r2_chem,
        "xgb_chem_rmse": rmse_chem,
        "xgb_full_model": xgb_full,
        "xgb_chem_model": xgb_chem,
        "feature_cols_full": feature_cols_full
    }

def main():
    print("=" * 95)
    print("XGBOOST CHRONOLOGICAL SPLIT THREE WAYS + FORMULA BASELINE AUDIT")
    print("=" * 95)
    
    df = pd.read_csv("data/daily_combined.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["month"] = df["Date"].dt.month
    
    # Run each cohort
    res_10 = evaluate_cohort("10 Verified Cities", VERIFIED_10_CITIES, df)
    res_5 = evaluate_cohort("5 Expansion Cities", EXPANSION_5_CITIES, df)
    res_15 = evaluate_cohort("All 15 Cities", ALL_15_CITIES, df)
    
    cohorts = [res_10, res_5, res_15]
    
    print("\nDATASET & CHRONOLOGICAL SPLIT COMPOSITION (Split Date: 2024-05-15):")
    print(f"{'Cohort':<22} | {'Cities':<6} | {'Total Records':<14} | {'Train (<05-15)':<15} | {'Test (>=05-15)':<15}")
    print("-" * 85)
    for c in cohorts:
        print(f"{c['cohort']:<22} | {c['n_cities']:<6} | {c['total_records']:<14} | {c['n_train']:<15} | {c['n_test']:<15}")
        
    print("\n" + "=" * 95)
    print("MODEL PERFORMANCE SUMMARY ACROSS THE THREE SPLITS")
    print("=" * 95)
    print(f"{'Cohort':<22} | {'Formula R²':<12} | {'Formula RMSE':<14} | {'XGBoost R²':<12} | {'XGBoost RMSE':<14}")
    print("-" * 85)
    for c in cohorts:
        print(f"{c['cohort']:<22} | {c['formula_r2']:<12.4f} | {c['formula_rmse']:<14.2f} | {c['xgb_full_r2']:<12.4f} | {c['xgb_full_rmse']:<14.2f}")
        
    print("\n" + "=" * 95)
    print("DETAILED BREAKDOWN: FULL FEATURES (4 Pollutants + Month + City) vs PURE CHEMICAL (4 Pollutants Only)")
    print("=" * 95)
    print(f"{'Cohort':<22} | {'Config':<30} | {'Features':<10} | {'Test R²':<10} | {'Test RMSE':<10}")
    print("-" * 95)
    for c in cohorts:
        print(f"{c['cohort']:<22} | {'(a) Formula Baseline':<30} | {'Rules':<10} | {c['formula_r2']:<10.4f} | {c['formula_rmse']:<10.2f}")
        print(f"{c['cohort']:<22} | {'(b) XGBoost (4 Pollutants+Mo+City)':<30} | {len(c['feature_cols_full']):<10} | {c['xgb_full_r2']:<10.4f} | {c['xgb_full_rmse']:<10.2f}")
        print(f"{c['cohort']:<22} | {'(c) XGBoost (4 Pollutants Only)':<30} | {4:<10} | {c['xgb_chem_r2']:<10.4f} | {c['xgb_chem_rmse']:<10.2f}")
        print("-" * 95)

if __name__ == "__main__":
    main()

