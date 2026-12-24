# 🛰️ VayuDrishti — वायु दृष्टि
## Geospatial Atmospheric Research Prototype & Machine Learning Platform
### Bharatiya Antariksh Hackathon 2026 (BAH-2026) — Challenge 03

[![ISRO BAH 2026](https://img.shields.io/badge/ISRO-BAH%202026-00F0FF?style=for-the-badge&logo=satellite&logoColor=white)]()
[![Challenge](https://img.shields.io/badge/Challenge-03-7000FF?style=for-the-badge)]()
[![Open Science](https://img.shields.io/badge/Open%20Science-100%25%20Free%20%26%20Secure-00E5A0?style=for-the-badge)]()
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)]()
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

> [!IMPORTANT]
> **Disclaimer:** Student research prototype, not an official CPCB or ISRO product; the values shown come from a saved hourly snapshot (not live) and differ from the official 24-hour AQI. Developed solely for academic evaluation in the Bharatiya Antariksh Hackathon 2026.

**Live demo:** https://vayu-drishti-isro-2026.streamlit.app/ (saved snapshot, not live data; see the age shown on each page)

---

## 🎯 National Mission & Operational Context

India spans **3.28 million km²** and is home to **1.4 Billion citizens**, yet the nation's ground monitoring infrastructure comprises only **~300 continuous air quality monitoring stations (CAAQMS)**. 

This creates a critical spatial monitoring void: **Large parts of India, including many villages and smaller district headquarters, have no continuous ground monitoring station.**

**VayuDrishti (वायु दृष्टि)** is a student research prototype designed to explore bridging this spatial divide. Developed for academic evaluation in **Bharatiya Antariksh Hackathon 2026**, VayuDrishti integrates Copernicus Sentinel-5P TROPOMI satellite columns, continuous CPCB CAAQMS ground truth, free numerical weather models, and deep learning sequence architectures into an atmospheric sentinel prototype.

---

## 🌟 Prototype Capabilities (100% Free & Secure)

### 1. ⚡ Geospatial Radar (<0.4s Render)
- **High-Definition ESRI World Imagery:** High-resolution satellite basemap with glowing neon cyan (`#00F2FE`) district boundary vector rendering.
- **Sub-Second Performance:** Replaced websocket-bound rendering with cached HTML components and geometry-simplified polygons (reduced from 30.4 MB to 2.77 MB).
- **100% Dynamic Filtering:** Select any Indian State or UT to dynamically auto-center, auto-zoom, recalculate 6-month historical trends, and extract state-specific Top 10 Highest-AQI Districts across 594 districts (Census 2001 boundaries).

### 1b. 📡 Hourly CPCB Snapshot Telemetry & Instant AQI (CO Excluded)
- **Saved hourly snapshot (513 CPCB stations in the 22 Dec 2026 snapshot; the count changes with each snapshot):** Paginates all raw records (3,885 in that snapshot) from `data.gov.in` via free resources, cached per-page in `data/cpcb_raw_records.json` to allow seamless resuming.
- **Strict CPCB NAQI Rules:** Requires $\ge 3$ valid criteria pollutants, at least one particulate matter ($\text{PM}_{2.5}$ or $\text{PM}_{10}$), and rejection of readings exceeding upper physical ceilings.
- **CO Excluded (Unverified Upstream Unit):** Analysis of the upstream `data.gov.in` feed revealed no `unit` field and live CO values ranging from $2.0$ to $133.0$ (median $39.0$), which is $10\times$ to $50\times$ higher than verified ambient concentrations ($0.12\text{ mg/m}^3$ median in `data/daily_combined.csv`). Under standard CPCB piecewise formulas ($50\text{ mg/m}^3$ Severe ceiling), this inflated 47.6% of stations to AQI 500. CO is excluded with the explicit code rule `# CO excluded: unit unverified in the data.gov.in feed`, restoring alignment with true particulate smog in the Indo-Gangetic Plain.
- **Transparent Labelling:** All air-quality numbers are strictly labeled **“Instant AQI (hourly reading, CO excluded)”**. The term "official AQI" is never used.

### 2. 🛰️ Direct Google Earth Engine Satellite Telemetry (Sentinel-5P HCHO)
- **Tropospheric Formaldehyde (HCHO) Column Density:** Ingests Copernicus Sentinel-5P TROPOMI Level-3 offline product (`COPERNICUS/S5P/OFFL/L3_HCHO`) across all 594 Indian districts (Census 2001 boundaries) via Google Earth Engine (`gee_satellite_hcho.py`).
- **Quality Assurance & Ingestion Filter (`qa_value`):**
  Source: Google Earth Engine Data Catalog (`COPERNICUS/S5P/OFFL/L3_HCHO`). Level-2 orbit data is gridded to Level-3 after filtering out pixels with `qa_value` below 50%.
- **593 District Statistics:** 14-day mean tropospheric density (7 to 21 Dec 2026) ranges from $3.52 \times 10^{-5}\text{ mol/m}^2$ (South Sikkim) to $3.00 \times 10^{-4}\text{ mol/m}^2$ (Kozhikode, Kerala), with median $1.47 \times 10^{-4}\text{ mol/m}^2$ ($8.87 \times 10^{15}\text{ molec/cm}^2$) and exactly zero negative values. It is a regional indicator, not a validated hotspot measure.

### 3. 🌀 Surface Wind & Dispersion Engine (Open-Meteo, fetched at report time)
- **100% Free & Secure HTTPS Telemetry:** Zero API keys, no account creation, and zero tracking.
- **Surface Wind Vectors:** Current wind speed (at report time), compass bearing, wind gusts, temperature, relative humidity, and barometric pressure.
- **Atmospheric Dispersion Index (ADI):** Computes atmospheric boundary layer ventilation vs. surface temperature inversion stagnation to predict whether pollutants will trap near breathing level or flush outward.

### 4. 🏛️ Air Quality Action Advisory (Delhi-NCR GRAP Reference)
- **Reference: Delhi-NCR GRAP framework, not applicable nationwide:** Illustrative action guidance stages:
  - **Pre-GRAP / Normal:** AQI ≤ 200 (Routine monitoring)
  - **GRAP Stage I (Poor):** AQI 201–300 (Anti-dust, biomass burning ban, water misting)
  - **GRAP Stage II (Very Poor):** AQI 301–400 (Diesel generator bans, augmented transit, parking surcharges)
  - **GRAP Stage III (Severe):** AQI 401–450 (Construction/demolition bans, BS-III/BS-IV vehicle bans)
  - **GRAP Stage IV (Severe+ / Emergency):** AQI > 450 (Truck bans, 50% WFH, school closures)
- **Dual-Track Protocols:** Generates simultaneous municipal enforcement directives and vulnerable citizen health guidelines for research reference.

### 5. 📄 In-Memory VayuDrishti Student Project Report Generator (PDF)
- **Academic Project Reports:** Powered by ReportLab, generates student project atmospheric reports for any Indian district on demand.
- **Comprehensive Content:** Features observed AQI, AI predictions (for CAAQMS historical stations), estimated Sentinel-5P HCHO column density, wind vectors, ADI scores, and Delhi-NCR GRAP reference guidance.
- **100% Offline & In-Memory:** Generates bytes directly in memory with zero cloud file storage or third-party telemetry leakage.

### 6. 🔬 Explainable AI (SHAP & Feature Attribution)
- **SHAP TreeExplainer:** Decomposes the marginal contribution (Δ AQI) of PM2.5, PM10, NO2, SO2, month, and city (station) indicators.
- **Plotly Attribution Visualizations:** Identifies whether particulate matter or photochemical smog is driving localized air toxicity.

### 7. 🚨 Automated Early Warning Sentinel & Persistent Database
- **SQLite Hazard Store:** Persistent transaction logging in `data/alerts_history.db`.
- **Manual Alert Dispatch:** GitHub Actions workflow (`.github/workflows/aqi_alert_cron.yml`, started manually with workflow_dispatch) and optional SMTP dispatch.

---

## 🏗️ Technical Architecture

```mermaid
graph TD
    subgraph Data Layer [100% Free & Secure Data Streams]
        S5P[🛰️ Copernicus Sentinel-5P TROPOMI L3]
        CPCB[📡 CPCB Ground CAAQMS / data.gov.in]
        WX[💨 Open-Meteo ECMWF/GFS Numerical Model]
        GEO[🗺️ Survey of India District Polygons]
    end

    subgraph Intelligence Core [Local Processing]
        IDW[📐 Inverse Distance Weighting Spatial Interpolator]
        DL[🧠 CNN-BiLSTM Temporal Attention Forecaster]
        XGB[🧮 Multi-Pollutant XGBoost Regressor]
        SHAP[🔬 SHAP TreeExplainer XAI Engine]
        ADI[🌀 Atmospheric Dispersion & Ventilation Model]
    end

    subgraph Action & Policy Layer [Governance & Public Health Guidance]
        GRAP[🏛️ Delhi-NCR GRAP Reference Engine]
        PDF[📄 ReportLab Student Project Report Generator]
        ALERT[🚨 Persistent SQLite Sentinel & SMTP Dispatch]
    end

    subgraph Presentation Layer [Streamlit UI]
        RADAR[🗺️ Radar & Map]
        PRED[🤖 AI District Forecaster]
        RANK[🏆 Top 50 Ranking]
        LAB[🧠 Neural Network Lab]
    end

    S5P --> IDW
    CPCB --> IDW
    IDW --> DL
    IDW --> XGB
    WX --> ADI
    DL --> RADAR
    XGB --> SHAP --> LAB
    ADI --> PRED
    GRAP --> PRED
    GRAP --> PDF
    ADI --> PDF
    IDW --> ALERT
```

---

## 📊 Empirical Model Benchmarks & Validation Matrix

Trained and tested on **2,565 real daily ground records** (`data/daily_combined.csv`) across 15 major Indian continuous stations with chronological out-of-time test splitting:

| Model Architecture | Operational Task | Validation Protocol | Test R² | Test RMSE |
|:---|:---|:---|:---:|:---:|
| **Persistence Baseline (Tomorrow = Today)** | Naive Autocorrelation Benchmark | Chronological Out-of-Time Test | **0.8556** | **22.83** |
| **Multi-Pollutant XGBoost Regressor** | Chemical Sub-Index Inversion | Chronological split, train before 2024-05-15 (10 verified cities) | **0.9019** | **21.02** |
| **CNN-BiLSTM + Attention** | Next-Day Sequence Forecast | Chronological Out-of-Time Test (single seed (42)) | **0.8443** | **23.71** |
| **2-Layer Deep LSTM Baseline** | Next-Day Autoregressive Sequence | Chronological Out-of-Time Test (mean of 5 seeds) | **0.8631 ± 0.0022** | **22.23 ± 0.18** |

### 🧮 Multi-Pollutant XGBoost Chronological Split (Three-Cohort Breakdown)
Evaluated on the chronological test split (`Train < 2024-05-15`, `Test >= 2024-05-15`) across continuous monitoring vs. expansion stations:

| Cohort Group | Stations Included | Train / Test Days | Formula Baseline R² | XGBoost Test R² | XGBoost Test RMSE | Interpretation & Reliability |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| **10 Verified Cities** | Delhi, Mumbai, Chennai, Kolkata, Bengaluru, Hyderabad, Ahmedabad, Lucknow, Patna, Puducherry | 1,291 / 437 | 0.8499 (RMSE 26.01) | **0.9019** | **21.02** | **10 verified cities = primary result** (Continuous hourly telemetry; ML beats formula by +0.0520 R²) |
| **5 Expansion Cities** | Guwahati, Thiruvananthapuram, Dehradun, Jodhpur, Raipur | 628 / 209 | 0.8098 (RMSE 17.89) | 0.6884 | 22.90 | **lower reliability: the formula performs better here** (CPCB formula 0.8098 > ML 0.6884; cause not established) |
| **All 15 Cities Combined** | All 15 CAAQMS continuous stations | 1,919 / 646 | 0.8446 (RMSE 23.69) | **0.8797** | **20.84** | Combined 15-city evaluation: ML achieves R² = 0.8797 vs Formula R² = 0.8446 (+0.0351 R²); cause of expansion gap not established |

*Verified = daily pollutants rebuilt cell by cell from raw 15-minute CPCB exports (0 mismatches). Daily AQI: 1,736 of 2,640 rows rebuilt from data/hourly_master.csv; the 904 expansion-city AQI rows have no raw source. The raw hourly files behind data/hourly_master.csv have not yet been compared.*

> **Scientific Disclosure:** In the 5-seed chronological evaluation (`models/lstm_reproducible_metrics.json`), the 2-layer LSTM ($R^2 = 0.8631 \pm 0.0022$, RMSE $22.23 \pm 0.18$) beats the naive persistence baseline ($R^2 = 0.8556$, RMSE $22.83$) by a small margin, whereas CNN-BiLSTM-Attention ($R^2 = 0.8443$, RMSE $23.71$, single seed 42) does not. In atmospheric time series, day-to-day autocorrelation is exceptionally strong, meaning that today's measured AQI is the single strongest predictor of tomorrow's AQI unless multi-modal synoptic weather changes occur. For the 5 expansion cities, notice that the deterministic CPCB sub-index formula outperforms XGBoost ($R^2 = 0.8098$ vs $0.6884$), underscoring the note displayed in the UI: *"lower reliability: the formula performs better here"*.

---

## ⚠️ Limitations

1. **Instant Hourly Readings vs. Official 24-Hour NAQI:** Instant AQI values displayed across the dashboard come from the saved hourly CPCB snapshot and are instantaneous hourly readings and differ from official CPCB National Air Quality Index (NAQI) bulletins, which require 24-hour moving averages. Hourly data can fluctuate rapidly due to localized meteorological dispersion.
2. **CO Unit Unverified Upstream:** Carbon Monoxide (CO) is excluded from instant AQI calculations (`# CO excluded: unit unverified in the data.gov.in feed`) due to unverified upstream units in the data.gov.in feed. In historical training data (`data/daily_combined.csv`), CO concentrations are present and verified in mg/m³.
3. **Ground Station Spatial Sparsity:** Continuous monitoring stations (~300 active nationwide) are heavily clustered in Tier-1 metropolitan areas. 90%+ of Indian districts have no inside continuous stations; their values are estimated via Inverse Distance Weighting (IDW) interpolation from neighboring stations within 300 km.
4. **Single-Station Districts:** Districts with only one continuous station cannot be cross-checked against internal peer sensors and are labeled "Measured (1 station)". To prevent false alarms, automated email alerts require a district median derived from at least 2 stations that passed automated checks.
5. **Regional ML Generalization:** On the 10 verified primary cities, multi-pollutant XGBoost outperforms the deterministic formula (+0.0520 R²). However, on the 5 expansion cities, the deterministic formula outperforms XGBoost (R² 0.8098 vs 0.6884; cause not established).
6. **Satellite Cloud Interference:** Sentinel-5P TROPOMI Level-3 pixels require cloud-free conditions (`qa_value > 0.5`). 14-day temporal compositing is applied to bridge cloud occlusion gaps.

---

## 📚 Data Sources and Licences

VayuDrishti is built strictly on open data and public scientific feeds:

1. **Central Pollution Control Board (CPCB) Telemetry:**
   - **Source:** Open Government Data (OGD) Platform India ([data.gov.in](https://data.gov.in/)), Resource ID `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` ("Real-time Air Quality Index from Various Locations").
   - **Licence:** National Data Sharing and Accessibility Policy (NDSAP) / Government Open Data License - India (GODL-India).
2. **Copernicus Sentinel-5P TROPOMI Offline Level-3 Products:**
   - **Source:** European Space Agency (ESA) / European Commission Copernicus program (`COPERNICUS/S5P/OFFL/L3_HCHO`), accessed via Google Earth Engine API.
   - **Licence:** Copernicus open access policy (free, full, and open data access).
3. **Numerical Weather Prediction (NWP):**
   - **Source:** Open-Meteo Weather API (incorporating ECMWF IFS and GFS models).
   - **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0).
4. **Administrative Boundaries:**
   - **Source:** Census of India 2001 district boundaries from DataMeet (CC BY 2.5 India), simplified: 593 districts plus one grey area named 'Data Not Available'. Credits and licences for all data: see `DATA_LICENCE.md`.
   - **Licence:** Open spatial dataset published for non-commercial research and academic use.
5. **Software Codebase:**
   - **Licence:** MIT License (see [`LICENSE`](LICENSE)).

---

## 🔮 Planned, Not Built

The following features were scoped during conceptualization but are **not implemented** in the current prototype:
1. **3 km Continuous Downscaled Grid:** Statistical/physical downscaling of Sentinel-5P tropospheric columns to a continuous 3 km spatial grid across India. (Current release uses actual district polygon geometry reduction with Sentinel-5P Level-3 14-day mean at native 5566 m resolution).
2. **Coastal Humidity & Marine Aerosol Correction:** Empirical aerodynamic corrections for maritime salt aerosol attenuation along the peninsular coastline.
3. **30-Day Seasonal HCHO Forecast:** Long-range chemical transport model projections for seasonal volatile organic compound (VOC) precursor anomalies.

---

## 📜 Empirical Evidence Log
Full terminal command execution logs, test outputs, API query records, and model training metrics are documented in [`docs/evidence-log.md`](docs/evidence-log.md).

---

## 🚀 Quickstart & Deployment

### Option A: Local Python Environment (Zero Cost)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MANIMARAN-V18/VayuDrishti-ISRO-BAH2026.git
   cd VayuDrishti-ISRO-BAH2026
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Mission Control Dashboard:**
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

---

### Option B: Zero-Touch Docker Container

1. **Build and run via Docker Compose:**
   ```bash
   docker compose up -d --build
   ```

2. **Access the platform:**
   - Web Dashboard: `http://localhost:8501`
   - Healthcheck: `http://localhost:8501/_stcore/health`

3. **Stop the container:**
   ```bash
   docker compose down
   ```

---

## 🔒 Security & Free Tier Commitment

- **100% Free Resources Only:** No paid cloud services, no proprietary APIs, no credit card requirements.
- **Zero Telemetry Leakage:** Streamlit usage tracking disabled (`gatherUsageStats = false`).
- **Local PDF Synthesis:** All bulletins are rendered in RAM using ReportLab without external document conversion services.
- **Open Data:** Uses only public Open Data (CPCB, data.gov.in, Copernicus Sentinel-5P, Open-Meteo).

---

## 👥 Authors & Team
- **Team ASTROTECH** — Bharatiya Antariksh Hackathon 2026 (BAH-2026)
- **Challenge 03:** Air Quality Monitoring & Satellite-Ground Fusion

