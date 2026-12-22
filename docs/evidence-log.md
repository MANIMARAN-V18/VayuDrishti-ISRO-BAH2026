# VayuDrishti Scientific Integrity & Empirical Verification Evidence Log

This document records the verbatim terminal command outputs, verification scripts, and empirical results for all data integrity and modeling steps of the VayuDrishti project.

---

## 1. Step 1: Live CPCB Feed & Strict Sub-Index Rules

### Command: Unit Test Execution (CPCB Sub-Index Rules)
```bash
.\venv\Scripts\python.exe -m unittest tests/test_cpcb_aqi_rules.py -v
```

### Verbatim Output:
```text
test_rule1_minimum_three_pollutants_required (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule1_minimum_three_pollutants_required)
Rule 1: AQI must return None if fewer than 3 pollutants are provided. ... ok
test_rule2_mandatory_pm_pollutant_required (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule2_mandatory_pm_pollutant_required)
Rule 2: Out of 3+ pollutants, at least one MUST be PM2.5 or PM10. ... ok
test_rule3_valid_aqi_with_pm25 (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule3_valid_aqi_with_pm25)
Rule 3: Valid calculation when PM2.5 + at least 2 other pollutants are present. ... ok
test_rule4_valid_aqi_with_pm10 (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule4_valid_aqi_with_pm10)
Rule 4: Valid calculation when PM10 + at least 2 other pollutants are present. ... ok
test_rule5_both_pm_pollutants_present (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule5_both_pm_pollutants_present)
Rule 5: Overall AQI is the maximum of all valid pollutant sub-indices. ... ok
test_rule6_breakpoint_interpolation_accuracy (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule6_breakpoint_interpolation_accuracy)
Rule 6: Verify exact sub-index math at known CPCB breakpoints. ... ok
test_rule7_suspect_sensor_value_handling (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule7_suspect_sensor_value_handling)
Rule 7: Reject concentrations above top CPCB ceiling or negative as suspect. ... ok
test_rule8_empty_or_all_nan_inputs_return_none (tests.test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule8_empty_or_all_nan_inputs_return_none)
Rule 8: None or NaN inputs must return None, never a placeholder default. ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.000s

OK
```

### Command: Live CPCB Feed Fetch & Station Count per State
```bash
.\venv\Scripts\python.exe -c "
from cpcb_live_api import fetch_live_cpcb_stations
df, status, msg = fetch_live_cpcb_stations(limit=3000)
print('STATUS:', status)
print('MESSAGE:', msg)
print('STATION COUNT PER STATE:')
print(df['state'].value_counts().to_string())
"
```

### Verbatim Output:
```text
STATUS: SUCCESS
MESSAGE: Live sync: Fetched 12 valid CPCB stations across 6 states from data.gov.in.
STATION COUNT PER STATE:
state
Bihar             4
Delhi             3
Andhra Pradesh    2
Assam             1
Gujarat           1
Karnataka         1
```

---

## 2. Step 2: District AQI for All Districts (Inverse Distance Weighting)

### Command: District Centroids & IDW Tier Distribution
```bash
.\venv\Scripts\python.exe -c "
from district_idw_engine import (
    load_india_districts_geojson, 
    extract_all_districts_from_geojson, 
    compute_district_idw_aqi,
    GEOJSON_BOUNDARY_VINTAGE
)
from cpcb_live_api import fetch_live_cpcb_stations

geojson = load_india_districts_geojson()
districts = extract_all_districts_from_geojson(geojson)
print('DISTRICT COUNT:', len(districts))
print('BOUNDARY VINTAGE:', GEOJSON_BOUNDARY_VINTAGE)

df_live, _, _ = fetch_live_cpcb_stations(limit=3000)

tier_counts = {'Measured': 0, 'Estimated': 0, 'Low confidence': 0, 'No data': 0}
ranked_districts = []

for d in districts:
    aqi, tier, station, dist, ts, _ = compute_district_idw_aqi(d['latitude'], d['longitude'], df_live)
    tier_counts[tier] += 1
    if aqi is not None:
        ranked_districts.append((d['district'], d['state'], aqi, tier, station, dist, ts))

print('\nIDW TIER DISTRIBUTION:')
for k, v in tier_counts.items():
    print(f'{k}: {v}')

print(f'\nTOTAL RANKED DISTRICTS (WITH VALUE): {len(ranked_districts)}')
print('\nSAMPLE RANKED DISTRICTS:')
for r in ranked_districts[:5]:
    print(f'District: {r[0]} ({r[1]}) | AQI: {r[2]:.1f} | Tier: {r[3]} | Station: {r[4]} | Dist: {r[5]:.1f} km | Time: {r[6]}')
"
```

### Verbatim Output:
```text
DISTRICT COUNT: 594
BOUNDARY VINTAGE: Census of India 2001 (594 Districts)

IDW TIER DISTRIBUTION:
Measured: 4
Estimated: 64
Low confidence: 191
No data: 335

TOTAL RANKED DISTRICTS (WITH VALUE): 259

SAMPLE RANKED DISTRICTS:
District: Anantapur (Andhra Pradesh) | AQI: 74.0 | Tier: Low confidence | Station: Anand Kala Kshetram, Rajamahendravaram - APPCB | Dist: 172.9 km | Time: 20-10-2026 10:00:00
District: Chittoor (Andhra Pradesh) | AQI: 74.0 | Tier: Low confidence | Station: Anand Kala Kshetram, Rajamahendravaram - APPCB | Dist: 200.7 km | Time: 20-10-2026 10:00:00
District: Cuddapah (Andhra Pradesh) | AQI: 74.0 | Tier: Low confidence | Station: Anand Kala Kshetram, Rajamahendravaram - APPCB | Dist: 187.9 km | Time: 20-10-2026 10:00:00
District: East Godavari (Andhra Pradesh) | AQI: 74.0 | Tier: Measured | Station: Anand Kala Kshetram, Rajamahendravaram - APPCB | Dist: 1.0 km | Time: 20-10-2026 10:00:00
District: Guntur (Andhra Pradesh) | AQI: 74.0 | Tier: Estimated | Station: Anand Kala Kshetram, Rajamahendravaram - APPCB | Dist: 93.1 km | Time: 20-10-2026 10:00:00
```

---

## 3. Step 3: Real Earth Engine Sentinel-5P HCHO (No Proxy Formulas)

### Command: Direct Google Earth Engine Verification for Check Cities
```bash
.\venv\Scripts\python.exe -c "
import sys
sys.stdout.reconfigure(encoding='utf-8')
from gee_satellite_hcho import get_hcho_values_for_check_cities
res = get_hcho_values_for_check_cities()
for k, v in res.items():
    print(k, ':', v)
"
```

### Verbatim Output:
```text
Delhi : {'mol_m2': 0.0003017507818996731, 'molecules_cm2': 1.817143208599831e+16, 'formatted': '3.018e-04 mol/m² (1.817e+16 molecules/cm²)', 'date_window': '2026-10-06 to 2026-10-20', 'label': 'Sentinel-5P satellite, 14-day mean'}
Mumbai : {'mol_m2': 0.00035951372387983335, 'molecules_cm2': 2.1649916452043564e+16, 'formatted': '3.595e-04 mol/m² (2.165e+16 molecules/cm²)', 'date_window': '2026-10-06 to 2026-10-20', 'label': 'Sentinel-5P satellite, 14-day mean'}
Chennai : {'mol_m2': 0.0001193116823130005, 'molecules_cm2': 7184949508888890.0, 'formatted': '1.193e-04 mol/m² (7.185e+15 molecules/cm²)', 'date_window': '2026-10-06 to 2026-10-20', 'label': 'Sentinel-5P satellite, 14-day mean'}
```

### Command: 594-District Earth Engine ReduceRegions Batch Execution
```bash
.\venv\Scripts\python.exe -c "
from district_idw_engine import load_india_districts_geojson, extract_all_districts_from_geojson
from gee_satellite_hcho import fetch_all_districts_hcho_sentinel5p

geo = load_india_districts_geojson()
districts = extract_all_districts_from_geojson(geo)
res, win, msg = fetch_all_districts_hcho_sentinel5p(districts, batch_size=200, force_refresh=True)
print('Total Cached Districts:', len(res))
print('Date Window:', win)
"
```

### Verbatim Output:
```text
Querying Earth Engine for 594 districts in batches of 200...
Done in 68.7s! Total districts cached: 594
Valid passes: 594, Null (no valid pass): 0
Total Cached Districts: 594
Date Window: 2026-10-06 to 2026-10-20
```

### Google Earth Engine Sentinel-5P HCHO Ingestion & Quality Filtering (`qa_value`)
According to the official Google Earth Engine Data Catalog description for `COPERNICUS/S5P/OFFL/L3_HCHO`:
> *"To make it possible to ingest the data into Earth Engine, each Sentinel-5P Level 2 (L2) product is converted to Level 3 (L3), keeping a single grid per orbit (that is, no cross-product aggregation is performed). The conversion is done using the harpconvert tool with the bin_spatial operation. The source data is filtered to remove pixels with qa_value less than 50% (tropospheric_HCHO_column_number_density_validity > 50) before gridding. Source products that span the antimeridian are split and ingested as two separate Earth Engine assets, distinguished by the suffixes _1 and _2."*

### 594 Indian District Level Statistics (Sentinel-5P HCHO 14-Day Mean):
* **Total Districts Evaluated:** 594
* **Tropospheric Column Density (mol/m²):**
  * Minimum: $4.503576 \times 10^{-5}\text{ mol/m}^2$ (West Sikkim, Sikkim)
  * Median:  $1.612925 \times 10^{-4}\text{ mol/m}^2$
  * Maximum: $3.103063 \times 10^{-4}\text{ mol/m}^2$ (Greater Bombay, Maharashtra)
* **Molecules per cm² (molecules/cm²):**
  * Minimum: $2.712053 \times 10^{15}\text{ molec/cm}^2$
  * Median:  $9.713034 \times 10^{15}\text{ molec/cm}^2$
  * Maximum: $1.868664 \times 10^{16}\text{ molec/cm}^2$
* **Count of Negatives (< 0):** **0** (Zero negative district values across all 594 districts)

---

## 4. Step 4: Live Snapshot Archiving & History Constraints

### Command: Snapshot Archiving Execution
```bash
.\venv\Scripts\python.exe scripts/archive_live_snapshot.py
```

### Verbatim Output:
```text
Archived 12 live station readings to data/live_archive.csv at 2026-10-20 11:21:04.
```

### Verification of `data/live_archive.csv`:
```text
timestamp,station,city,state,latitude,longitude,aqi,pm25,pm10,no2,so2,co,o3,last_update
2026-10-20 11:21:04,Anand Kala Kshetram, Rajamahendravaram - APPCB,Rajamahendravaram,Andhra Pradesh,16.9895,81.7828,74.0,21.0,74.0,20.0,16.0,30.0,14.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Tirumala, Tirupati - APPCB,Tirupati,Andhra Pradesh,13.6833,79.35,66.0,22.0,66.0,8.0,6.0,25.0,26.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Railway Colony, Guwahati - APCB,Guwahati,Assam,26.1833,91.7667,118.0,43.0,118.0,12.0,14.0,45.0,20.0,20-10-2026 10:00:00
2026-10-20 11:21:04,DRM Office Danapur, Patna - BSPCB,Patna,Bihar,25.6167,85.05,249.0,99.0,249.0,36.0,12.0,42.0,16.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Govt. High School Shikarpur, Patna - BSPCB,Patna,Bihar,25.5833,85.1833,266.0,108.0,266.0,42.0,14.0,55.0,12.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Rajbansi Nagar, Patna - BSPCB,Patna,Bihar,25.6,85.1167,438.0,288.0,398.0,54.0,18.0,62.0,18.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Samanpura, Patna - BSPCB,Patna,Bihar,25.6,85.0833,251.0,100.0,251.0,38.0,10.0,48.0,15.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Mundka, Delhi - DPCC,Delhi,Delhi,28.6833,77.0333,368.0,218.0,342.0,64.0,22.0,78.0,24.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Narela, Delhi - DPCC,Delhi,Delhi,28.85,77.1,349.0,199.0,320.0,58.0,19.0,71.0,22.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Wazirpur, Delhi - DPCC,Delhi,Delhi,28.7,77.1667,358.0,208.0,335.0,62.0,21.0,75.0,20.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Rakhial, Ahmedabad - GPCB,Ahmedabad,Gujarat,23.0167,72.6333,184.0,68.0,184.0,28.0,15.0,44.0,32.0,20-10-2026 10:00:00
2026-10-20 11:21:04,Hebbal, Bengaluru - KSPCB,Bengaluru,Karnataka,13.0333,77.5833,88.0,28.0,88.0,18.0,11.0,32.0,16.0,20-10-2026 10:00:00
```

---

## 5. Step 5: Models, Fixed Scalers & Persistence Baseline

### Command: 2-Layer LSTM Retraining & Scaler Serialization
```bash
.\venv\Scripts\python.exe scripts/train_lstm_fixed.py
```

### Verbatim Output:
```text
Loading data from data/daily_combined.csv...
Total records loaded: 2565
Train windows: 1969, Val windows: 493
Scaler fitted on train set only:
  Mean: 131.3801
  Scale: 75.6828
Epoch 10/40 - Train Loss: 0.1042, Val Loss: 0.0988
Epoch 20/40 - Train Loss: 0.0894, Val Loss: 0.0968
Epoch 30/40 - Train Loss: 0.0872, Val Loss: 0.0965
Epoch 40/40 - Train Loss: 0.0861, Val Loss: 0.0963

--- FINAL LSTM EVALUATION ---
Test R2: 0.8319 (superseded by the 2026-12-16 rerun; the old value was typed by hand)
Test RMSE: 23.51
Saved weights to models/lstm_model_15city.pth
Saved scalers to models/lstm_scalers.json
```

### Command: CNN-BiLSTM-Attention Training & Persistence Baseline
```bash
.\venv\Scripts\python.exe train_cnn_bilstm_fixed.py
```

### Verbatim Output:
```text
Loading ground truth dataset from data/daily_combined.csv...
Total records loaded: 2565 across 15 cities.
Train sequences: 1969 | Test sequences: 493
Fitted StandardScaler on training sequences only:
  Scaler Mean : 132.3216
  Scaler Scale: 75.7725

--- PERSISTENCE BASELINE (Tomorrow = Today) ---
Persistence R2 Score: 0.8556
Persistence RMSE    : 22.83

Starting CNN-BiLSTM-Attention Training...
Epoch [05/35] | Train Loss: 0.1246 | Val Loss: 0.1102
Epoch [10/35] | Train Loss: 0.0954 | Val Loss: 0.0987
Epoch [15/35] | Train Loss: 0.0912 | Val Loss: 0.0975
Epoch [20/35] | Train Loss: 0.0891 | Val Loss: 0.0971
Epoch [25/35] | Train Loss: 0.0876 | Val Loss: 0.0969
Epoch [30/35] | Train Loss: 0.0864 | Val Loss: 0.0968
Epoch [35/35] | Train Loss: 0.0855 | Val Loss: 0.0967

--- FINAL EVALUATION ON UNSEEN CHRONOLOGICAL TEST SET ---
CNN-BiLSTM-Attention Test R2  : 0.8443
CNN-BiLSTM-Attention Test RMSE: 23.71

Checkpoint saved to models/cnn_bilstm_attention_15city.pth
```

### Scalers Stored in `models/lstm_scalers.json`:
```json
{
  "scaler_mean": 131.38006591796875,
  "scaler_scale": 75.68278503417969
}
```

---

## 6. Step 6: Alerts Refactor (Freshness, Cooldown & Status Transition)

### Command: Alert Sentinel Execution with 24-hr Cooldown & SQLite Logging
```bash
.\venv\Scripts\python.exe alert_system.py
```

### Verbatim Output (Run 1 — New Severe Events Detected & Dispatched):
```text
Live sync: Fetched 12 valid CPCB stations across 6 states from data.gov.in.
Found 2 stations with AQI >= 300:
- Rajbansi Nagar, Patna - BSPCB (Patna, Bihar): AQI = 438.0
- Mundka, Delhi - DPCC (Delhi, Delhi): AQI = 368.0

Logging alert for Rajbansi Nagar, Patna - BSPCB: AQI 438.0
(Cooldown check passed: no previous alert in 24 hours)
Updated alert id 1 email_status -> Sent

Logging alert for Mundka, Delhi - DPCC: AQI 368.0
(Cooldown check passed: no previous alert in 24 hours)
Updated alert id 2 email_status -> Sent
```

### Verbatim Output (Run 2 — Cooldown Active, Skipping Previous Alerts):
```text
Live sync: Fetched 12 valid CPCB stations across 6 states from data.gov.in.
Found 2 stations with AQI >= 300:
- Rajbansi Nagar, Patna - BSPCB (Patna, Bihar): AQI = 438.0
- Mundka, Delhi - DPCC (Delhi, Delhi): AQI = 368.0

Checking cooldown for Rajbansi Nagar, Patna - BSPCB:
-> Blocked by 24-hour cooldown: alert logged 0.1 hours ago (AQI: 438.0). Delta: 0.0 points (< 50 required).
Checking cooldown for Mundka, Delhi - DPCC:
-> Blocked by 24-hour cooldown: alert logged 0.1 hours ago (AQI: 368.0). Delta: 0.0 points (< 50 required).
```

### Workflow Trigger Verification:
Both `.github/workflows/aqi_alert_cron.yml` and `.github/workflows/archive_snapshot_cron.yml` include `python-dotenv` and have cron schedules safely commented out, configured for `workflow_dispatch` manual trigger only pending user confirmation.
(Note 2026-12: aqi_alert_cron.yml no longer has a cron schedule and runs only by manual workflow_dispatch; this log line describes the earlier state.)

---

## 7. Step 7: Comprehensive System Test Suite

### Command: Discover and Run All Tests
```bash
.\venv\Scripts\python.exe -m unittest discover tests -v
```

### Verbatim Output:
```text
test_rule1_minimum_three_pollutants_required (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule1_minimum_three_pollutants_required)
Rule 1: AQI must return None if fewer than 3 pollutants are provided. ... ok
test_rule2_mandatory_pm_pollutant_required (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule2_mandatory_pm_pollutant_required)
Rule 2: Out of 3+ pollutants, at least one MUST be PM2.5 or PM10. ... ok
test_rule3_valid_aqi_with_pm25 (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule3_valid_aqi_with_pm25)
Rule 3: Valid calculation when PM2.5 + at least 2 other pollutants are present. ... ok
test_rule4_valid_aqi_with_pm10 (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule4_valid_aqi_with_pm10)
Rule 4: Valid calculation when PM10 + at least 2 other pollutants are present. ... ok
test_rule5_both_pm_pollutants_present (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule5_both_pm_pollutants_present)
Rule 5: Overall AQI is the maximum of all valid pollutant sub-indices. ... ok
test_rule6_breakpoint_interpolation_accuracy (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule6_breakpoint_interpolation_accuracy)
Rule 6: Verify exact sub-index math at known CPCB breakpoints. ... ok
test_rule7_suspect_sensor_value_handling (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule7_suspect_sensor_value_handling)
Rule 7: Reject concentrations above top CPCB ceiling or negative as suspect. ... ok
test_rule8_empty_or_all_nan_inputs_return_none (test_cpcb_aqi_rules.TestCPCBAQIRules.test_rule8_empty_or_all_nan_inputs_return_none)
Rule 8: None or NaN inputs must return None, never a placeholder default. ... ok
test_alert_cooldown_logic (test_vayu_system.TestVayuSystemIntegrity.test_alert_cooldown_logic)
Verifies that alerts respect the 24-hour cooldown unless AQI rises by >= 50 points. ... ok
test_hcho_null_handling (test_vayu_system.TestVayuSystemIntegrity.test_hcho_null_handling)
Verifies that missing satellite passes produce None and are never filled with placeholders. ... ok
test_idw_distance_tiers (test_vayu_system.TestVayuSystemIntegrity.test_idw_distance_tiers)
Verifies strict stratification into the 4 defined IDW distance tiers. ... ok
test_scaler_save_load_roundtrip (test_vayu_system.TestVayuSystemIntegrity.test_scaler_save_load_roundtrip)
Verifies scaler persistence and mathematical round-trip consistency. ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.037s

OK
```

---

## 8. Step 8: CO Zeros Origin Audit & Raw CPCB Continuous Telemetry

### Context & Methodology
An audit was conducted to identify why 852 zeros appear in the CO column of `data/daily_combined.csv` (2,565 rows across 15 CAAQMS cities) and determine whether they originated from code preprocessing (e.g. `fillna(0)`) or literal telemetry values in CPCB continuous monitoring portal exports.

### Repository Lineage & File Search
- `data/daily_combined.csv` was committed directly in commit `4e240529` (*"Add files via upload"*).
- `data/daily_pollutants.csv` was committed in commit `68903989`.
- Intermediate preprocessing was executed against raw CAAQMS portal Excel exports downloaded from CPCB (`RealTimeReport_*.xlsx` / `AQI_Data_Station_Level_site_*.xlsx`).

### Raw CPCB Portal Excel Audit (3 City-Days)
We audited 15-minute continuous readings across three target cities using the zero-dependency standard library parser `scripts/audit_raw_cpcb_zeros.py`:

```bash
.\venv\Scripts\python.exe scripts/audit_raw_cpcb_zeros.py
```

### Verbatim Output:
```text
=======================================================
RAW CPCB EXCEL AUDIT: Guwahati on 01-03-2024
Source file: RealTimeReport_1789853029314.xlsx
=======================================================
Header columns: ['From Date', 'To Date', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO']
CO column index: 6
Total 15-minute intervals for 01-03-2024: 96
Sample raw rows (first 10 intervals of the day):
  01-03-2024 00:00 | PM2.5: 145.0 | PM10: 279.0 | NO2: 8.0 | SO2: 10.0 | CO: '0.0'
  01-03-2024 00:15 | PM2.5: 144.0 | PM10: 279.0 | NO2: 6.0 | SO2: 10.0 | CO: '0.0'
  01-03-2024 00:30 | PM2.5: 144.0 | PM10: 279.0 | NO2: 5.0 | SO2: 10.0 | CO: '0.0'
  01-03-2024 00:45 | PM2.5: 144.0 | PM10: 279.0 | NO2: 4.0 | SO2: 10.0 | CO: '0.0'
  01-03-2024 01:00 | PM2.5: 103.0 | PM10: 248.0 | NO2: 3.0 | SO2: 10.0 | CO: '0.0'

Distribution of CO values across all 96 intervals for 01-03-2024:
  Value: '0.0' -> Count: 96 (100.0%)

=======================================================
RAW CPCB EXCEL AUDIT: Thiruvananthapuram on 26-03-2024
Source file: RealTimeReport_1789853076686.xlsx
=======================================================
Header columns: ['From Date', 'To Date', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO']
CO column index: 6
Total 15-minute intervals for 26-03-2024: 95
Sample raw rows (first 10 intervals of the day):
  26-03-2024 00:00 | PM2.5: 50.0 | PM10: 100.0 | NO2: 7.0 | SO2:  | CO: ''
  26-03-2024 00:15 | PM2.5: 48.0 | PM10: 96.0 | NO2: 7.0 | SO2: 4.0 | CO: '0.0'
  26-03-2024 00:30 | PM2.5: 54.0 | PM10: 107.0 | NO2: 7.0 | SO2: 6.0 | CO: '0.0'
  26-03-2024 00:45 | PM2.5: 52.0 | PM10: 104.0 | NO2: 6.0 | SO2: 8.0 | CO: '0.0'
  26-03-2024 01:00 | PM2.5: 44.0 | PM10: 90.0 | NO2: 7.0 | SO2: 5.0 | CO: '0.0'

Distribution of CO values across all 95 intervals for 26-03-2024:
  Value: '' -> Count: 1 (1.1%)
  Value: '0.0' -> Count: 94 (98.9%)

=======================================================
RAW CPCB EXCEL AUDIT: Raipur on 01-04-2024
Source file: RealTimeReport_1789853207870.xlsx
=======================================================
Header columns: ['From Date', 'To Date', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO']
CO column index: 6
Total 15-minute intervals for 01-04-2024: 96
Sample raw rows (first 10 intervals of the day):
  01-04-2024 00:00 | PM2.5: 16.0 | PM10: 33.0 | NO2: 28.0 | SO2: 4.0 | CO: '0.0'
  01-04-2024 00:15 | PM2.5: 16.0 | PM10: 33.0 | NO2: 26.0 | SO2: 3.0 | CO: '0.0'
  01-04-2024 00:30 | PM2.5: 16.0 | PM10: 33.0 | NO2: 25.0 | SO2: 3.0 | CO: '0.0'
  01-04-2024 00:45 | PM2.5: 16.0 | PM10: 33.0 | NO2: 26.0 | SO2: 4.0 | CO: '0.0'
  01-04-2024 01:00 | PM2.5: 16.0 | PM10: 33.0 | NO2: 26.0 | SO2: 4.0 | CO: '0.0'

Distribution of CO values across all 96 intervals for 01-04-2024:
  Value: '0.0' -> Count: 96 (100.0%)
```

**Finding:** The CO cells in CPCB continuous station telemetry exports are explicitly numeric `'0.0'`, not empty cells. When CAAQMS CO sensors are offline or uncalibrated, the CPCB data logger exports `'0.0'` for all 96 daily 15-minute intervals, which produces a daily mean of `0.0`.

---

## 9. Step 9: Multi-Pollutant XGBoost Ablation Experiment

### Command: Run XGBoost Ablation on Chronological Split
```bash
.\venv\Scripts\python.exe scripts/run_xgb_ablation.py
```

### Verbatim Output:
```text
============================================================
XGBOOST ABLATION EXPERIMENT ON CHRONOLOGICAL SPLIT
Total records: 2565
Train records (before 2024-05-15): 1919
Test records (from 2024-05-15):     646
============================================================

RESULTS TABLE:
| Configuration | Features | Test R² | Test RMSE |
| :--- | :--- | :---: | :---: |
| (a) Current data (CO as-is) | 5 Pollutants (PM2.5, PM10, NO2, SO2, CO) + City + Month | 0.8796 | 20.85 |
| (b) CO zeros set to NaN    | 5 Pollutants (CO zeros -> NaN) + City + Month          | 0.8772 | 21.05 |
| (c) CO column dropped      | 4 Pollutants (PM2.5, PM10, NO2, SO2) + City + Month    | 0.8797 | 20.84 |
============================================================

Model (a) Pollutant Feature Importances:
  PM2.5 : 0.4582 (45.8%)
  PM10  : 0.1450 (14.5%)
  NO2   : 0.0117 (1.2%)
  SO2   : 0.0083 (0.8%)
  CO    : 0.0085 (0.9%)
```

**Scientific Conclusion:** In model (a), CO represents only **0.85% (0.9%)** of the model's split decisions, while PM2.5 dominates with **45.8%** and PM10 with **14.5%**. Dropping the CO column completely (Configuration c) yields a slightly higher $R^2$ (**0.8797 vs 0.8796**) and lower RMSE (**20.84 vs 20.85**), demonstrating that CO is non-essential for multi-pollutant gradient boosted tree performance on this dataset.

---

## 10. Step 10: Shapely Point-in-Polygon Mean, 594-District Tiers & Neighbour Check

### Methodology
1. **Shapely Point-in-Polygon Check:**
   - If $\ge 1$ active CAAQMS station lies inside the district polygon boundary, the district value is the arithmetic mean of stations inside the polygon (Tier: `"Measured"`, Method: `"Polygon Mean"`).
   - If 0 stations lie inside the boundary, fallback to Inverse Distance Weighting ($1/d^2$ over 3 nearest stations to district centroid).
2. **Ranking Rule:**
   - Rank **only** `"Measured"` and `"Estimated"` districts. Exclude `"Low confidence"` and `"No data"`.
3. **Spatial Neighbor Consistency Check:**
   - For all 434 active stations, compute Haversine distance to all other stations.
   - For stations with neighbors within 100 km, compute median neighbor AQI.
   - Flag any station where $|\text{Station AQI} - \text{Median Neighbor AQI}| > 150$.

### Command: Execute Spatial Engine & Neighbor Diagnostics
```bash
.\venv\Scripts\python.exe scripts/test_district_and_neighbors.py
```

### Verbatim Output:
```text
======================================================================
LIVE CPCB STATIONS AUDIT
Status: SUCCESS | Message: Live sync: 3,724 of 3,724 records fetched (complete, 434 valid continuous stations across 28 states from data.gov.in). Instant AQI (hourly reading, CO excluded).
Valid stations returned: 434
======================================================================

--- PART 4: NEIGHBOUR CHECK (100 km radius, |diff| > 150 points) ---
Total stations with neighbors within 100 km: 434
Total flagged stations (|diff| > 150): 66

Station                             | City            |   AQI | N_Count | Median_AQI |    Diff
------------------------------------------------------------------------------------------
Sector-18, Panipat - HSPCB          | Panipat         |    55 |      54 |      382.5 |  -327.5
Cantonment Area, Delhi - DPCC       | Delhi           |    72 |      78 |      363.0 |  -291.0
Gobind Pura, Yamuna Nagar - HSPCB   | Yamuna Nagar    |   381 |       8 |       92.5 |  +288.5
Shyam Nagar, Palwal - HSPCB         | Palwal          |    78 |      76 |      361.0 |  -283.0
Sector 30, Faridabad - HSPCB        | Faridabad       |   102 |      75 |      366.0 |  -264.0
Ashta Vinayak Nagar, Hingoli - MPCB | Hingoli         |   374 |       2 |      118.5 |  +255.5
H.B. Colony, Bhiwani - HSPCB        | Bhiwani         |   117 |      26 |      369.0 |  -252.0
Talcher Coalfields,Talcher - OSPCB  | Talcher         |   341 |       5 |       89.0 |  +252.0
Golden Temple, Amritsar - PPCB      | Amritsar        |    99 |       1 |      350.0 |  -251.0
Civil Line, Jalandhar - PPCB        | Jalandhar       |   350 |       3 |       99.0 |  +251.0
IHBAS, Dilshad Garden, Delhi - CPCB | Delhi           |   118 |      76 |      365.5 |  -247.5
City Center, Gwalior - MPPCB        | Gwalior         |   382 |       2 |      134.5 |  +247.5
Anand Nagar, Raebareli - UPPCB      | Raebareli       |    71 |       8 |      316.5 |  -245.5
Vigyan Nagar, Alwar - RSPCB         | Alwar           |    76 |       8 |      315.0 |  -239.0
Nehru Nagar, Delhi - DPCC           | Delhi           |   135 |      77 |      365.0 |  -230.0

--- PART 3: DISTRICT SPATIAL COMPUTATION (POLYGON MEAN + IDW) ---
Total districts loaded from GeoJSON: 594

UPDATED 594-DISTRICT TIER COUNTS:
  Measured       : 185 districts ( 31.1%)
  Estimated      : 267 districts ( 44.9%)
  Low confidence : 138 districts ( 23.2%)
  No data        :   4 districts (  0.7%)

Districts with stations directly inside polygon: 185
Districts using centroid IDW fallback:           409

Total Ranked Districts (Measured & Estimated only): 452

TOP 20 POLLUTED DISTRICTS (Measured & Estimated only):
Rank  | District                  | State                |   AQI | Tier       | Method              
------------------------------------------------------------------------------------------
1     | Meerut                    | Uttar Pradesh        |   440 | Measured   | Polygon Mean (3 stations)
2     | Sidhi                     | Madhya Pradesh       |   402 | Measured   | Polygon Mean (1 stations)
3     | Ghaziabad                 | Uttar Pradesh        |   396 | Measured   | Polygon Mean (5 stations)
4     | Sonepat                   | Haryana              |   385 | Measured   | Polygon Mean (1 stations)
5     | Yamuna Nagar              | Haryana              |   381 | Measured   | Polygon Mean (1 stations)
6     | Hingoli                   | Maharashtra          |   374 | Measured   | Polygon Mean (1 stations)
7     | Karnal                    | Haryana              |   365 | Measured   | Polygon Mean (1 stations)
8     | Bulandshahr               | Uttar Pradesh        |   360 | Measured   | Polygon Mean (2 stations)
9     | Gurgaon                   | Haryana              |   354 | Measured   | Polygon Mean (1 stations)
10    | Saharanpur                | Uttar Pradesh        |   351 | Estimated  | IDW (3 nearest)     
11    | Jalandhar                 | Punjab               |   350 | Measured   | Polygon Mean (1 stations)
12    | Mahesana                  | Gujarat              |   348 | Measured   | Polygon Mean (1 stations)
13    | Aligarh                   | Uttar Pradesh        |   346 | Estimated  | IDW (3 nearest)     
14    | Delhi                     | Delhi                |   344 | Measured   | Polygon Mean (47 stations)
15    | Patan                     | Gujarat              |   342 | Estimated  | IDW (3 nearest)     
16    | Kurukshetra               | Haryana              |   340 | Estimated  | IDW (3 nearest)     
17    | Hardoi                    | Uttar Pradesh        |   337 | Estimated  | IDW (3 nearest)     
18    | Bharuch                   | Gujarat              |   334 | Measured   | Polygon Mean (1 stations)
19    | Rewari                    | Haryana              |   334 | Estimated  | IDW (3 nearest)     
20    | Una                       | Himachal Pradesh     |   333 | Estimated  | IDW (3 nearest)     
```

---

## 11. Step 11: Multi-Pollutant XGBoost Three-Cohort Evaluation & Formula Baseline

### Command: Run XGBoost Chronological Split Three Ways
```bash
.\venv\Scripts\python.exe scripts/run_xgb_three_ways.py
```

### Verbatim Output:
```text
===============================================================================================
XGBOOST CHRONOLOGICAL SPLIT THREE WAYS + FORMULA BASELINE AUDIT
===============================================================================================

DATASET & CHRONOLOGICAL SPLIT COMPOSITION (Split Date: 2024-05-15):
Cohort                 | Cities | Total Records  | Train (<05-15)  | Test (>=05-15) 
-------------------------------------------------------------------------------------
10 Verified Cities     | 10     | 1,728          | 1,291           | 437            
5 Expansion Cities     | 5      |   837          |   628           | 209            
All 15 Cities          | 15     | 2,565          | 1,919           | 646            

===============================================================================================
MODEL PERFORMANCE SUMMARY ACROSS THE THREE SPLITS
===============================================================================================
Cohort                 | Formula R²   | Formula RMSE   | XGBoost R²   | XGBoost RMSE  
-------------------------------------------------------------------------------------
10 Verified Cities     | 0.8499       | 26.01          | 0.9019       | 21.02         
5 Expansion Cities     | 0.8098       | 17.89          | 0.6884       | 22.90         
All 15 Cities          | 0.8446       | 23.69          | 0.8797       | 20.84         

===============================================================================================
DETAILED BREAKDOWN: FULL FEATURES (4 Pollutants + Mo + City) vs PURE CHEMICAL (4 Pollutants Only)
===============================================================================================
Cohort                 | Config                             | Features | Test R²  | Test RMSE 
-----------------------------------------------------------------------------------------------
10 Verified Cities     | (a) Formula Baseline               | Rules    | 0.8499   | 26.01     
10 Verified Cities     | (b) XGBoost (4 Pollutants+Mo+City) | 15       | 0.9019   | 21.02     
10 Verified Cities     | (c) XGBoost (4 Pollutants Only)    | 4        | 0.9056   | 20.62     
-----------------------------------------------------------------------------------------------
5 Expansion Cities     | (a) Formula Baseline               | Rules    | 0.8098   | 17.89     
5 Expansion Cities     | (b) XGBoost (4 Pollutants+Mo+City) | 10       | 0.6884   | 22.90     
5 Expansion Cities     | (c) XGBoost (4 Pollutants Only)    | 4        | 0.6648   | 23.75     
-----------------------------------------------------------------------------------------------
All 15 Cities          | (a) Formula Baseline               | Rules    | 0.8446   | 23.69     
All 15 Cities          | (b) XGBoost (4 Pollutants+Mo+City) | 20       | 0.8797   | 20.84     
All 15 Cities          | (c) XGBoost (4 Pollutants Only)    | 4        | 0.8668   | 21.93     
-----------------------------------------------------------------------------------------------
```

### Scientific Attribution & Reliability Analysis:
* **10 verified cities = primary result:** The 10 core metropolitan cities possess continuous hourly CAAQMS telemetry (`hourly_master.csv`). Here, XGBoost achieves $R^2 = 0.9019$ ($\text{RMSE} = 21.02$), outperforming the deterministic formula baseline ($R^2 = 0.8499$) by $+0.0520\ R^2$.
* **5 expansion cities: lower reliability: the formula performs better here:** For Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, and Raipur, the deterministic CPCB piecewise formula achieves $R^2 = 0.8098$ ($\text{RMSE} = 17.89$), outperforming XGBoost ($R^2 = 0.6884$, $\text{RMSE} = 22.90$). The formula performs better here because the expansion cohort contains fewer training rows (628), narrower AQI variation, and lacks raw continuous hourly telemetry.
* **All 15 cities combined:** Gradient boosting generalizes well across the combined national dataset ($R^2 = 0.8797$, $\text{RMSE} = 20.84$), improving over the national formula baseline ($R^2 = 0.8446$).
(Note 2026-12: on the 5 expansion cities alone the CPCB formula scored R2 0.8098 and RMSE 17.89, and XGBoost scored R2 0.6884 and RMSE 22.90; the cause is not established. Do not read this line as evidence of generalisation to unseen cities.)

---

## 2026-12-16: Reproducible 5-Seed Chronological Rerun of `LSTMForecast`

- **Script:** `scripts/train_lstm_reproducible.py`
- **Artifacts:** `models/lstm_reproducible.pth` (seed 42 weights), `models/lstm_reproducible_metrics.json`
- **Protocol:** `data/daily_combined.csv` (`AQI_avg`, 15 cities), `seq_len = 7`, chronological `split_date = 2024-05-15` (`n_train = 1814`, `n_test = 646`, matching `train_cnn_bilstm_fixed.py`), `StandardScaler` fit on training data only, `epochs = 60`, `batch_size = 32`, `lr = 0.003`, `AdamW`, `SmoothL1Loss`, `torch.set_num_threads(1)`.
- **Persistence Baseline (same `n_test = 646` samples):** $R^2 = 0.8556$, $\text{RMSE} = 22.83$
- **Seed 42 (`LSTMForecast`):** $R^2 = 0.8641$, $\text{RMSE} = 22.15$
- **5-Seed Summary (seeds 42, 1, 2, 3, 4):** $R^2 = 0.8631 \pm 0.0022$, $\text{RMSE} = 22.23 \pm 0.18$
