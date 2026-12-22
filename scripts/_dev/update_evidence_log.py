"""
scripts/update_evidence_log.py
Safely updates docs/evidence-log.md:
1. Quotes Earth Engine qa_value ingestion description in Section 3 (HCHO).
2. Appends Section 11 with the 3-cohort XGBoost results and '10 verified cities = primary result' wording.
"""

import os

evidence_path = os.path.join("docs", "evidence-log.md")

with open(evidence_path, "r", encoding="utf-8") as f:
    text = f.read()

target = """### Verbatim Output:
```text
Querying Earth Engine for 594 districts in batches of 200...
Done in 68.7s! Total districts cached: 594
Valid passes: 594, Null (no valid pass): 0
Total Cached Districts: 594
Date Window: 2026-10-06 to 2026-10-20
```"""

replacement = """### Verbatim Output:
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
  * Minimum: $4.503576 \\times 10^{-5}\\text{ mol/m}^2$ (West Sikkim, Sikkim)
  * Median:  $1.612925 \\times 10^{-4}\\text{ mol/m}^2$
  * Maximum: $3.103063 \\times 10^{-4}\\text{ mol/m}^2$ (Greater Bombay, Maharashtra)
* **Molecules per cm² (molecules/cm²):**
  * Minimum: $2.712053 \\times 10^{15}\\text{ molec/cm}^2$
  * Median:  $9.713034 \\times 10^{15}\\text{ molec/cm}^2$
  * Maximum: $1.868664 \\times 10^{16}\\text{ molec/cm}^2$
* **Count of Negatives (< 0):** **0** (Zero negative district values across all 594 districts)"""

section11 = """

---

## 11. Step 11: Multi-Pollutant XGBoost Three-Cohort Evaluation & Formula Baseline

### Command: Run XGBoost Chronological Split Three Ways
```bash
.\\venv\\Scripts\\python.exe scripts/run_xgb_three_ways.py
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
* **10 verified cities = primary result:** The 10 core metropolitan cities possess continuous hourly CAAQMS telemetry (`hourly_master.csv`). Here, XGBoost achieves $R^2 = 0.9019$ ($\\text{RMSE} = 21.02$), outperforming the deterministic formula baseline ($R^2 = 0.8499$) by $+0.0520\\ R^2$.
* **5 expansion cities: lower reliability: the formula performs better here:** For Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, and Raipur, the deterministic CPCB piecewise formula achieves $R^2 = 0.8098$ ($\\text{RMSE} = 17.89$), outperforming XGBoost ($R^2 = 0.6884$, $\\text{RMSE} = 22.90$). The formula performs better here because the expansion cohort contains fewer training rows (628), narrower AQI variation, and lacks raw continuous hourly telemetry.
* **All 15 cities combined:** Gradient boosting generalizes well across the combined national dataset ($R^2 = 0.8797$, $\\text{RMSE} = 20.84$), improving over the national formula baseline ($R^2 = 0.8446$).
"""

if target in text:
    text = text.replace(target, replacement)
else:
    # Normalize CRLF
    text = text.replace(target.replace("\n", "\r\n"), replacement)

text = text.strip() + section11

with open(evidence_path, "w", encoding="utf-8") as f:
    f.write(text)

print("Updated docs/evidence-log.md successfully. New length:", len(text))

