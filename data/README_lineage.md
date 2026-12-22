# VayuDrishti Dataset Provenance & Data Lineage Documentation

This document records the exact provenance, source files, preprocessing lineage, and validation characteristics of the datasets utilized in the VayuDrishti atmospheric sentinel system.

---

## 1. Master Training Dataset: `data/daily_combined.csv`

* **Total Records:** 2,565 daily station rows
* **Temporal Coverage:** January 1, 2024 to June 30, 2024 (182 days)
* **Spatial Scope:** 15 continuous ambient air quality monitoring stations (CAAQMS) across 15 Indian metropolitan centres:
  1. Ahmedabad (SVPI Airport Hansol — IITM)
  2. Bengaluru (Bapuji Nagar — KSPCB)
  3. Chennai (Alandur Bus Depot — CPCB)
  4. Dehradun (Doon University — UKPCB)
  5. Delhi (Anand Vihar — DPCC)
  6. Guwahati (IITG — PCBA)
  7. Hyderabad (Bollaram Industrial Area — TSPCB)
  8. Jodhpur (Collectorate — RSPCB)
  9. Kolkata (Ballygunge — WBPCB)
  10. Lucknow (B.R. Ambedkar University — UPPCB)
  11. Mumbai (Bandra Kurla Complex — MPCB)
  12. Patna (DRM Office Danapur — BSPCB)
  13. Puducherry (Jawahar Nagar — PPCC)
  14. Raipur (AIIMS — CECB)
  15. Thiruvananthapuram (Kariavattom — Kerala PCB)

---

## 2. Raw Source Files & Continuous Telemetry Lineage (`data/raw/`)

All 25 raw CPCB continuous monitoring portal Excel exports have been archived directly in `data/raw/`. The 15 primary stations represent continuous 15-minute readings used to build `data/daily_pollutants.csv` and `data/daily_combined.csv`, accompanied by 10 supplementary single-day / interval exports:

| # | Filename | Workspace Path | Station Name / City Context | Size (Bytes) | SHA-256 Checksum |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `RealTimeReport_1789851988722.xlsx` | `data/raw/RealTimeReport_1789851988722.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — January 2024: 01-01-2024 to 31-01-2024) | 112,663 | `3508f99653cbd7e0284504ef960370f192a7459319a9d988ea26db37b05bbc48` |
| 2 | `RealTimeReport_1789852082735.xlsx` | `data/raw/RealTimeReport_1789852082735.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — February 2024: 01-02-2024 to 29-02-2024) | 97,029 | `e49fe266056cd8d3f5032ccbcf6a47adbbb36cdb46d75cb486a10e907319cda3` |
| 3 | `RealTimeReport_1789852100924.xlsx` | `data/raw/RealTimeReport_1789852100924.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — March 2024: 01-03-2024 to 31-03-2024) | 59,017 | `f94b81f84b871e85e5f8a05e5c7f7c29d68c1804d0cbc59ddeefd878a5f3e625` |
| 4 | `RealTimeReport_1789852122993.xlsx` | `data/raw/RealTimeReport_1789852122993.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — April 2024: 01-04-2024 to 30-04-2024) | 69,560 | `ce2c177067d94e37646dd55f8af0104d60a2dae87f2b966087794290d531b26e` |
| 5 | `RealTimeReport_1789852143833.xlsx` | `data/raw/RealTimeReport_1789852143833.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — May 2024: 01-05-2024 to 31-05-2024) | 94,112 | `8b022217e646302741edcc7a9c57c54fbe12d07e10679ca525b5d4babecc7bce` |
| 6 | `RealTimeReport_1789852162130.xlsx` | `data/raw/RealTimeReport_1789852162130.xlsx` | Anand Vihar, Delhi - DPCC (Delhi — June 2024: 01-06-2024 to 30-06-2024) | 67,209 | `63a5da3267b710d6065ef861b604ea54a6684d368b5ae504c3c5b3fc029a0451` |
| 7 | `RealTimeReport_1789852303258.xlsx` | `data/raw/RealTimeReport_1789852303258.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — June 2024: 01-06-2024 to 30-06-2024) | 91,679 | `f48a0b5d95d65aae412f2ac3787c2c1c01491dc0aa8c18d62fcf498358a3fc49` |
| 8 | `RealTimeReport_1789852321142.xlsx` | `data/raw/RealTimeReport_1789852321142.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — May 2024: 01-05-2024 to 31-05-2024) | 96,348 | `eeee61a2fe061106f9d9abb137e608abd5510810da86adf98d4f117eed7ab2dc` |
| 9 | `RealTimeReport_1789852338810.xlsx` | `data/raw/RealTimeReport_1789852338810.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — April 2024: 01-04-2024 to 30-04-2024) | 92,414 | `97f8d4fa39f22818fca501537555992514a389318bab4ec7222f97436b773687` |
| 10 | `RealTimeReport_1789852357238.xlsx` | `data/raw/RealTimeReport_1789852357238.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — March 2024: 01-03-2024 to 31-03-2024) | 98,277 | `95f98be7a8e30dcbb41559dcfa346d7ba9814a423a177bba241d1229c0d6cd88` |
| 11 | `RealTimeReport_1789852374337.xlsx` | `data/raw/RealTimeReport_1789852374337.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — February 2024: 01-02-2024 to 29-02-2024) | 92,127 | `c7b2fa8b8d401ea15da4b1a6ff2cee87d95a3eff1c7758526ebd8cfad442ed8c` |
| 12 | `RealTimeReport_1789852405637.xlsx` | `data/raw/RealTimeReport_1789852405637.xlsx` | Bandra Kurla Complex, Mumbai - MPCB (Mumbai — January 2024: 01-01-2024 to 31-01-2024) | 120,379 | `ba0052af2c9c091d779afc070497148aa0e61438ac05758c3974edfb3052767f` |
| 13 | `RealTimeReport_1789852577764.xlsx` | `data/raw/RealTimeReport_1789852577764.xlsx` | Alandur Bus Depot, Chennai - CPCB (Chennai) | 560,705 | `df852449027b5aa4d82c75f7b0a2dba1cf4c23d59a3025c9d7b078f3c6d3ca0b` |
| 14 | `RealTimeReport_1789852654578.xlsx` | `data/raw/RealTimeReport_1789852654578.xlsx` | Ballygunge, Kolkata - WBPCB (Kolkata) | 581,239 | `83ea9280569eabeddee0f088fa7da74fa859c6143012f3231a65583726239dc3` |
| 15 | `RealTimeReport_1789852807871.xlsx` | `data/raw/RealTimeReport_1789852807871.xlsx` | Bapuji Nagar, Bengaluru - KSPCB (Bengaluru) | 537,809 | `eff9be014e8a5622b8416fbb2a39c870f5abe0fc541873eddff31d6089a9d773` |
| 16 | `RealTimeReport_1789852840132.xlsx` | `data/raw/RealTimeReport_1789852840132.xlsx` | Bollaram Industrial Area, Hyderabad - TSPCB (Hyderabad) | 539,370 | `ce07a12679380be4f4e0352878699025f22b47e73f5fbece3da61dd9ce35d390` |
| 17 | `RealTimeReport_1789852869366.xlsx` | `data/raw/RealTimeReport_1789852869366.xlsx` | Jawahar Nagar, Puducherry - PPCC (Puducherry) | 533,442 | `35d7933b5ac48f3e67688d5e6d64e29e83d79a105c24e99668d9442e0c2359e6` |
| 18 | `RealTimeReport_1789852905177.xlsx` | `data/raw/RealTimeReport_1789852905177.xlsx` | B R Ambedkar University, Lucknow - UPPCB (Lucknow) | 569,743 | `5770c6298fbfcf3cf5616a4f9ca8e744c43fed80e8ded4c1b57ac2a400f540a0` |
| 19 | `RealTimeReport_1789852942471.xlsx` | `data/raw/RealTimeReport_1789852942471.xlsx` | DRM Office Danapur, Patna - BSPCB (Patna) | 580,490 | `9614eacb423ebbd700df4b7d8761db37b4072224c91ede1e160bec230840a9bc` |
| 20 | `RealTimeReport_1789852983133.xlsx` | `data/raw/RealTimeReport_1789852983133.xlsx` | SVPI Airport Hansol, Ahmedabad - IITM (Ahmedabad) | 506,361 | `6ca9bac7c3e53b4b303506a56cc613dba67d34259a2a09221589ab86a2998e73` |
| 21 | `RealTimeReport_1789853029314.xlsx` | `data/raw/RealTimeReport_1789853029314.xlsx` | IITG, Guwahati - PCBA (Guwahati) | 569,824 | `11373d0d27d72674d21ed7b24cdc5239235424f7b89dea975b78ab6bbd5a39ab` |
| 22 | `RealTimeReport_1789853076686.xlsx` | `data/raw/RealTimeReport_1789853076686.xlsx` | Kariavattom, Thiruvananthapuram - Kerala PCB (Thiruvananthapuram) | 569,119 | `1eb57a9f8636471ef771960852c57d187b0123c7071cefc99fde92452e1f02ad` |
| 23 | `RealTimeReport_1789853112280.xlsx` | `data/raw/RealTimeReport_1789853112280.xlsx` | Doon University, Dehradun - UKPCB (Dehradun) | 577,120 | `dba53470e501abf6f97c60fa51e1fa6944a44d7d5ea690fc190dfeed9ad4f6e1` |
| 24 | `RealTimeReport_1789853164689.xlsx` | `data/raw/RealTimeReport_1789853164689.xlsx` | Collectorate, Jodhpur - RSPCB (Jodhpur) | 568,913 | `e5126355d3c20ad82ac3ec1785403fb96451ffb97b1346785c1c22a8387b3ce5` |
| 25 | `RealTimeReport_1789853207870.xlsx` | `data/raw/RealTimeReport_1789853207870.xlsx` | AIIMS, Raipur - CECB (Raipur) | 489,846 | `cb4c2d4be26f48e22e6a798f861bdf4469e6bc95ba0db561a07ea08df1e947cf` |

---

## 3. Merge Scripts & Reproducibility Pipeline

> **Note on Reconstruction:** These merge scripts (`scripts/merge_pollutants.py`, `scripts/merge_combined.py`, `scripts/merge_5cities_expansion.py`) were reconstructed on **24 Oct 2026** to provide full end-to-end data lineage and reproducibility from raw CPCB continuous telemetry files to the master training dataset.
>
> **Single Station Confirmation:** Forensic analysis of `sharedStrings.xml` across all 15 raw CPCB Excel exports confirms that **each city in the dataset corresponds to exactly ONE continuous ambient air quality monitoring station (CAAQMS)**, rather than a multi-station metropolitan spatial average:
> 1. **Ahmedabad:** SVPI Airport Hansol, Ahmedabad - IITM
> 2. **Bengaluru:** Bapuji Nagar, Bengaluru - KSPCB
> 3. **Chennai:** Alandur Bus Depot, Chennai - CPCB
> 4. **Dehradun:** Doon University, Dehradun - UKPCB
> 5. **Delhi:** Anand Vihar, Delhi - DPCC
> 6. **Guwahati:** IITG, Guwahati - PCBA
> 7. **Hyderabad:** Bollaram Industrial Area, Hyderabad - TSPCB
> 8. **Jodhpur:** Collectorate, Jodhpur - RSPCB
> 9. **Kolkata:** Ballygunge, Kolkata - WBPCB
> 10. **Lucknow:** B R Ambedkar University, Lucknow - UPPCB
> 11. **Mumbai:** Bandra Kurla Complex, Mumbai - MPCB
> 12. **Patna:** DRM Office Danapur, Patna - BSPCB
> 13. **Puducherry:** Jawahar Nagar, Puducherry - PPCC
> 14. **Raipur:** AIIMS, Raipur - CECB
> 15. **Thiruvananthapuram:** Kariavattom, Thiruvananthapuram - Kerala PCB
>
> **Cell-by-Cell Rebuild Audit:** Rebuilding `daily_combined.csv` from source via `scripts/merge_combined.py` into `data/daily_combined_rebuilt.csv` yields exactly 2,565 rows and 8 columns with **0 cell mismatches** across all 20,520 cells compared to `data/daily_combined.csv`.

Located in [`scripts/`](file:///e:/pro/VayuDrishti-ISRO-BAH2026/scripts/):
1. **`scripts/merge_pollutants.py`:**
   * Ingests the 15-minute raw interval readings from each CPCB Excel file.
   * Extracts columns `PM2.5`, `PM10`, `NO2`, `SO2`, and `CO`.
   * Computes daily arithmetic means per city and date, outputting `data/daily_pollutants.csv`.
2. **`scripts/merge_combined.py`:**
   * Inner joins daily continuous CAAQMS AQI (`daily_master_15city.csv`) with daily criteria pollutant concentrations (`daily_pollutants.csv`) on `['City', 'Date']`.
   * Produces the canonical 2,565-row dataset `data/daily_combined.csv`.
3. **`scripts/merge_5cities_expansion.py`:**
   * Explicitly isolates and processes the 5 expansion stations (Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, Raipur).

---

## 4. Root Cause of Carbon Monoxide (CO) Zeros

A forensic audit of the raw 15-minute continuous monitoring reports across multiple cities confirmed the origin of the 852 zeros in `daily_combined.csv`:
* **Guwahati on 01-03-2024:** 96 out of 96 intervals (100.0%) contain literal `'0.0'` in `RealTimeReport_1789853029314.xlsx`.
* **Thiruvananthapuram on 26-03-2024:** 94 out of 95 intervals (98.9%) contain `'0.0'` in `RealTimeReport_1789853076686.xlsx`.
* **Raipur on 01-04-2024:** 96 out of 96 intervals (100.0%) contain literal `'0.0'` in `RealTimeReport_1789853207870.xlsx`.
* **Lucknow (02-Feb, 03-Feb, 05-Feb 2024):** 100.0% of intervals report `'0.0'` in `RealTimeReport_1789852905177.xlsx`.
* **Kolkata (06-Feb, 19-Feb, 20-Feb 2024):** 95-100% of intervals report `'0.0'` in `RealTimeReport_1789852654578.xlsx`.
* **Puducherry (04-Feb, 13-Feb, 14-Feb 2024):** 98.0% of intervals report `'0.0'` in `RealTimeReport_1789852869366.xlsx`.

**Conclusion:** The zeros were not generated by artificial imputation or `fillna(0)` in software. When continuous station CO gas analyzers are zeroed, offline, or uncalibrated, the CPCB telemetry logger exports explicitly numeric `'0.0'`, which directly produces a daily mean of `0.0`.

---

## 5. Hourly Master Telemetry & Daily Master Rebuild Lineage

* **Source File:** `data/hourly_master.csv` (also present at `E:\project\vayuDrishti\hourly_master.csv`)
* **File Size:** 1,354,580 bytes
* **Total Continuous Hourly Records:** 39,909 rows
* **SHA-256 Checksum:** `16B3EBB2E2B91EF1435C8D6CB3A835A14BAC73FD1171E37FFB25253F72CB96F2`
* **Columns:** `['Date', 'Hour', 'AQI', 'City']`
* **Temporal Scope:** January 1, 2024 to June 30, 2024
* **Spatial Scope:** 10 continuous monitoring metropolitan stations (Ahmedabad, Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Lucknow, Mumbai, Patna, Puducherry).

### Reconstruction Pipeline (`scripts/rebuild_daily_master.py`):
1. **Hourly Telemetry Aggregation:** Grouped `hourly_master.csv` by `['City', 'Date']`, computing arithmetic mean AQI rounded to 2 decimal places (`AQI_avg`).
2. **10-City Comparison Audit:** Rebuilt 1,736 daily records for the 10 CAAQMS stations:
   * **Matched Records:** 1,736 of 1,736 rows (100.0%)
   * **Max Absolute Difference:** `0.000000`
   * **Cell Mismatches (> 0.01):** **0 mismatches** across all 1,736 cells.
3. **15-City Expansion Union:** Combined with the 904 records from the 5 expansion cities (Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, Raipur) into `data/daily_master_15city_rebuilt.csv`:
   * **Total 15-City Records:** 2,640 rows
   * **Total Cell Mismatches (> 0.01):** **0 mismatches** across all 2,640 rows.


