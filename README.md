# AegisPulse — AI Disaster Risk & Preparedness Intelligence

A full-stack AI web application built with **React.js, Vite, Chart.js, Leaflet + OpenStreetMap, Python, FastAPI, pandas, NumPy, scikit-learn, and SQLite**. It analyzes historical disaster records, daily weather observations, and geographic exposure/vulnerability attributes to highlight risk patterns, explain contributing factors, handle incomplete coverage transparently, and recommend reference preparedness actions.

> **Important Distinction (Planning Support Only):**  
> This application analyzes historical patterns, recorded environmental observations, and scenario stress-tests for **preparedness planning**. It is **NOT** a validated real-time meteorological forecast, nowcast, or official emergency warning. Always consult official meteorological agencies and local civil-defense authorities for live advisories and evacuation orders.

---

## 1. Tech Stack

- **Frontend:** React.js (`react` 19) + Vite, **Chart.js** (`chart.js`) for factor attribution, multi-hazard comparison, 14-day precursor timeline, and validation charts, and **Leaflet + OpenStreetMap** (`leaflet`) for interactive geographic exposure mapping.
- **Backend & API:** **Python 3.12**, **FastAPI**, **Uvicorn**, Pydantic.
- **Data & AI/ML:** **SQLite** (`data/disaster_intel.db`), **pandas**, **NumPy**, **scikit-learn** (`Pipeline`, `StandardScaler`, `LogisticRegression`, `roc_auc_score`, `brier_score_loss`), plus optional Gemini / OpenAI generative briefings via environment variables.

---

## 2. Datasets & Exploratory Study

Three CSV datasets and a cited reference guidance catalog live in `data/` and are automatically ingested into SQLite (`data/disaster_intel.db`) via [database.py](backend/database.py):

1. **[locations.csv](data/locations.csv)** (`10` locations):
   - Covers `coastal_delta`, `river_floodplain`, `urban_basin`, `mountain_slope`, `semi_arid_plain`, and `estuarine_island`.
   - `LOC-09` (*Sundarban Creek Outpost*) intentionally omits `drainage_capacity_index` and `shelter_capacity_per_1000`.
2. **[weather_observations.csv](data/weather_observations.csv)** (`10,217` daily rows across `2023-01-01` to `2025-12-31`):
   - `LOC-01`–`LOC-08`: 100% date coverage (`1,096 / 1,096` days); `LOC-06` and `LOC-08` omit `river_level_m` (ridge/semi-arid terrain).
   - `LOC-09` (*partial_sensors*): `1,004 / 1,096` days (`91.6%`), including a 90-day early-2024 outage plus missing pressure/soil moisture readings.
   - `LOC-10` (*sparse_station*): `445 / 1,096` days (`40.6%`), with missing soil moisture and wind gust readings.
3. **[historical_events.csv](data/historical_events.csv)** (`51` events: `23` Flood, `10` Cyclone, `10` Heatwave, `8` Landslide).
4. **[preparedness_guidance.json](data/preparedness_guidance.json)**: General preparedness reference actions adapted from UNDRR, NDMA, WHO, and IFRC community preparedness frameworks.

---

## 3. Explicit Modeling Assumptions

1. **Trailing Precursor Windows:** Environmental risk is aggregated over trailing 3/5/7/14-day windows using NumPy/pandas rather than single-day snapshots.
2. **No Target Leakage:** `scikit-learn` `LogisticRegression` classifiers train strictly on 20 environmental, seasonal, and static geographic/drainage features—never on historical event counts.
3. **Conservative Imputation with Uncertainty Widening:** Missing station attributes or sensor readings are conservatively imputed, widening the `[low, high]` uncertainty band and lowering the confidence badge (`High` / `Moderate` / `Low`).
4. **Geographic Plausibility Guardrails:** When a location has zero local precedent and incompatible terrain (e.g., cyclonic surge >350 km inland at >400 m elevation, or landslides on <45 m low-relief plains), direct risk probability is attenuated with an explicit explanation.
5. **SQLite Persistence:** CSV datasets are synced into normalized SQLite tables (`locations`, `weather_observations`, `historical_events`, `guidance_metadata`), and interactive runs are logged to `analysis_runs`.

---

## 4. How to Run

### Install Dependencies (One-Time Setup)
```powershell
pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
```

### Option A: Single-Server Mode (Recommended)
FastAPI serves both the REST API (`/api/*`) and the built React + Chart.js + Leaflet frontend (`frontend/dist`):
```powershell
python -m backend.server
```
Open **`http://127.0.0.1:8050`** in your browser.

### Option B: Two-Server Development Mode (Hot Reload)
- Terminal 1 (FastAPI backend on port `8050`):
  ```powershell
  python -m backend.server
  ```
- Terminal 2 (Vite + React dev server on port `5173`, proxying `/api` to `8050`):
  ```powershell
  cd frontend
  npm run dev
  ```
  Open **`http://localhost:5173`**.

### Run the Automated Test Suite (All 51 Historical Events + FastAPI + SQLite)
```powershell
python -m tests.test_disaster_intelligence
```

### Run the Exploratory Data Study
```powershell
python scripts/study_data.py
```
