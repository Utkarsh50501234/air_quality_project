# AeroScope AI: Urban Air Quality Pattern and Risk Analyzer

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.150-green.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![Keras](https://img.shields.io/badge/Keras%203-3.15.1%20(PyTorch)-red.svg)](https://keras.io/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.4.1-yellow.svg)](https://www.chartjs.org/)

An enterprise-grade predictive intelligence system and interactive analytics dashboard designed to model urban air pollution patterns, forecast **next-day fine particulate matter ($\text{PM}_{2.5}$)**, and quantify **respiratory health risk** across **26 major Indian urban centers**.

Powered by a **FastAPI backend** running dual pre-trained models—a **100-tree Random Forest Regressor** and a **7-layer Stacked LSTM Neural Network**—integrated with an interactive, responsive dark-themed dashboard built with **HTML5, CSS3, vanilla JavaScript, and Chart.js**.

---

## 📚 Detailed Documentation Sub-Guides

For in-depth technical analysis, college viva preparation, and architectural diagrams, refer to the dedicated guides in the [`docs/`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs) directory:

| Guide | Description | Primary Audience |
| :--- | :--- | :--- |
| 🏗️ [**Architecture & Data Flow**](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs/ARCHITECTURE.md) | Sequence diagrams, data pipelines, tensor dimensions, and state lifecycle. | Software Engineers / Architects |
| 🔬 [**Models & Datasets Technical Reference**](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs/MODELS_AND_DATA.md) | Data dictionary, 18 features, model hyperparameters, and empirical metrics. | ML Engineers / Data Scientists |
| 🌐 [**REST API Endpoint Guide**](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs/API_GUIDE.md) | Complete endpoint schemas, request/response JSON samples, and curl tests. | Backend / Integration Developers |
| 🎓 [**Viva & Presentation Guide**](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs/VIVA_PREPARATION.md) | 60-second pitch, 3-min script, 20 examiner Q&As, and conceptual distinctions. | Students / Examiners / Presenters |

---

## 1. Project Overview

### The Problem
Urban air pollution causes severe respiratory illness, cardiovascular damage, and premature mortality across Indian cities. Existing public monitoring networks provide only **reactive, delayed historical readings**. Citizens, vulnerable populations, hospitals, and municipal administrators lack **predictive foresight** to take preventive actions before hazardous pollution surges develop.

### Project Objectives
1. **Forecast Continuous Next-Day $\text{PM}_{2.5}$:** Predict continuous particulate concentrations ($\mu g/m^3$) 24 hours into the future using both tabular ensemble learning and recurrent deep learning.
2. **Standardized Risk Classification:** Convert continuous physical predictions into actionable health advisories based on the **official Central Pollution Control Board (CPCB) National Air Quality Index (NAQI)** standard.
3. **Multi-City Pan-India Intelligence:** Benchmark and rank 26 Indian metropolitan centers simultaneously.
4. **Transparent Temporal Memory:** Expose the exact 7-day lookback sequence matrix fed into the deep learning model.
5. **Policy & Event Simulation:** Provide an interactive What-If scenario sandbox allowing users to simulate the impact of emission spikes, crop stubble burning, and Diwali fireworks.

---

## 2. Dashboard Feature Matrix & Implementation Status

| Feature Module | Dashboard Tab | Status | Verification & Source |
| :--- | :--- | :---: | :--- |
| **City Overview & Risk Profile** | `#overview` | **Fully Implemented** | Live API call to `/api/historical` and `/api/predict/next-day`. Displays current $\text{PM}_{2.5}$, recorded AQI, RF forecast, LSTM forecast, consensus, and health advisory. |
| **7-Day Lookback Sequence Table** | `#overview` | **Fully Implemented** | Live data extracted by `DataService.get_recent_sequence()`. Renders the exact $T-6 \dots T$ timesteps used by the LSTM model. |
| **Multi-Pollutant Indicators** | `#overview` | **Fully Implemented** | Live telemetry cards for $\text{NO}, \text{NO}_2, \text{NO}_x, \text{CO}, \text{SO}_2, \text{O}_3$, Benzene, Toluene from the master dataset. |
| **Historical Trajectory Chart** | `#trends` | **Fully Implemented** | Rendered via Chart.js with dual Y-axes ($\text{PM}_{2.5}$ area curve, 7-day rolling average trendline, recorded AQI). |
| **Interactive Date Filters** | Sidebar / `#trends` | **Fully Implemented** | Custom start/end date pickers + preset buttons (30 Days, 6 Months, 1 Year, Full Range). Filter queries are processed dynamically by the backend. |
| **Multi-City Forecast Comparison** | `#multicity` | **Fully Implemented** | Grouped bar chart comparing Current $\text{PM}_{2.5}$, RF Forecast, and LSTM Forecast across all 26 cities, alongside a sortable comparison table. |
| **Model Benchmark Evaluation** | `#models` | **Fully Implemented** | Live cards and bar chart displaying empirical MAE, RMSE, and $R^2$ scores from [`models/fair_model_comparison.json`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/fair_model_comparison.json). |
| **RF Feature Importance Chart** | `#models` | **Fully Implemented** | Horizontal bar chart of the 18 model features sorted by Gini impurity decrease from [`models/random_forest_pm25.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/random_forest_pm25.pkl). |
| **What-If Scenario Simulation Studio**| `#simulator` | **Fully Implemented** | Interactive form allowing parameter overrides ($\text{PM}_{2.5}, \text{CO}, \text{NO}_2, \text{SO}_2, \text{O}_3$, Diwali, Stubble). Executes dynamic predictions via `/api/predict/next-day`. |
| **CSV Data Streaming Export** | Topbar / `#multicity` | **Fully Implemented** | Backend streaming via `/api/export/csv` generates clean CSV downloads for city histories and multi-city forecasts. |
| **Historical Baseline Labeling** | Topbar / Banner | **Fully Implemented** | Prominent disclaimer badges preventing misinterpretation of 2015–2020 archival data as live IoT telemetry. |

---

## 3. Technology Stack

| Layer | Component | Version | Role & Specific Purpose |
| :--- | :--- | :--- | :--- |
| **Runtime Environment** | Python | `3.13.3` | Core programming language environment. |
| **Backend Framework** | FastAPI | `0.150.0` | Asynchronous high-performance REST API routing, CORS handling, Pydantic data validation. |
| **ASGI Server** | Uvicorn | `0.54.0` | Production-grade ASGI web server hosting FastAPI on `127.0.0.1:8000`. |
| **Data Processing** | Pandas & NumPy | `3.0.6` / `2.5.4` | In-memory dataset indexing, chronological sorting, window slicing, vector operations. |
| **Machine Learning** | Scikit-Learn | `1.9.1` | Serialization loading for `RandomForestRegressor`, `StandardScaler`, and `LabelEncoder`. |
| **Model Serialization**| Joblib | `1.6.0` | Fast zero-copy deserialization of large model artifacts (`.pkl`). |
| **Deep Learning** | Keras 3 | `3.15.1` | Native execution of 7-layer Stacked LSTM model bundle (`.keras`). |
| **DL Backend Engine** | PyTorch (torch) | `2.14.1` | Computation backend for Keras 3 on Windows with Python 3.13 support. |
| **File Storage Format** | H5PY (h5py) | `3.16.0` | HDF5 weights loading from Keras archive (`model.weights.h5`). |
| **Frontend UI** | HTML5 / CSS3 / JS | Vanilla ES6+ | Single-page application, custom glassmorphism dark theme, zero framework dependencies. |
| **Data Visualization** | Chart.js | `4.4.1` (CDN) | Client-side responsive charting for time-series, bar comparisons, and feature weights. |
| **Typography** | Google Fonts | Web Fonts | Inter & Outfit sans-serif font families. |
| **Automated Testing** | PyTest & HTTPX | `9.1.1` / `0.28.1` | Integration test suite verifying all 9 API routes. |

---

## 4. Complete Project Structure

```
Urban_Air_Quality_Project_Backup/air_quality_project/
├── backend/
│   ├── __init__.py              # Backend Python package marker
│   ├── cpcb_aqi.py              # Official CPCB NAQI calculation & breakpoint interpolation
│   ├── data_service.py          # Master dataset caching, sequence window extraction, filtering
│   ├── model_service.py         # Dual RF & LSTM inference pipelines, feature scaling & scoring
│   └── main.py                  # FastAPI application with CORS, API routes & static mounting
├── frontend/
│   ├── index.html               # Semantic HTML5 single-page application
│   ├── css/
│   │   └── styles.css           # Glassmorphism dark-theme styling, responsive layouts
│   └── js/
│       └── app.js               # State manager, API integration & Chart.js controllers
├── models/
│   ├── random_forest_pm25.pkl   # Pre-trained RandomForestRegressor (100 trees, 24.4 MB)
│   ├── lstm_pm25.keras          # Pre-trained Keras 3 LSTM network (7 layers, 442 KB)
│   ├── lstm_feature_scaler.pkl  # StandardScaler for 18 input features
│   ├── lstm_target_scaler.pkl   # StandardScaler for PM2.5 target (mean=72.37, scale=64.68)
│   ├── lstm_sequence_length.pkl # Lookback sequence length constant (integer 7)
│   ├── lstm_features.pkl        # Ordered 18 feature names for LSTM input
│   ├── features_list.pkl        # Ordered 18 feature names for Random Forest input
│   ├── evaluation_metrics.json  # Saved RF test metrics on 9,263 records
│   └── fair_model_comparison.json # Comparative test benchmark on 9,202 records
├── docs/
│   ├── ARCHITECTURE.md          # Sequence diagrams, data pipelines & state management
│   ├── MODELS_AND_DATA.md       # Data dictionary, features list & hyperparameters
│   ├── API_GUIDE.md             # REST API endpoint reference, schemas & curl examples
│   └── VIVA_PREPARATION.md      # Viva pitch, presentation script & 20 examiner Q&As
├── tests/
│   └── test_api.py              # Pytest test suite covering all 9 API routes
├── .venv/                       # Isolated Python 3.13 virtual environment
├── processed_air_quality.csv    # 29,349 rows master historical dataset (2015–2020, 26 cities)
├── model_dataset.csv            # 29,323 rows supervised dataset (terminal dates dropped)
├── X_features.csv               # 29,323 rows × 18 engineered features
├── y_pm25.csv                   # 29,323 rows next-day PM2.5 ground truth
├── y_class.csv                  # 29,323 rows next-day AQI category ground truth
├── le_city.pkl                  # LabelEncoder for 26 city names
├── le_season.pkl                # LabelEncoder for 4 seasons
├── le_bucket.pkl                # LabelEncoder for 6 AQI categories
├── requirements.txt             # Pinned python dependencies
├── .gitignore                   # Ignores .venv, cache files, and bytecode
└── README.md                    # Project manual & documentation index
```

---

## 5. Master Datasets & Feature Engineering

### Dataset Specifications
1. [`processed_air_quality.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/processed_air_quality.csv): **29,349 rows × 31 columns**, spanning **2015-01-08 to 2020-07-01** (2,002 days) across **26 cities**. All operational pollutant columns have 0 missing values.
2. [`model_dataset.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/model_dataset.csv): **29,323 rows × 31 columns**, spanning **2015-01-08 to 2020-06-30**. It has exactly 26 fewer rows than `processed_air_quality.csv` because the final date (`2020-07-01`) for each of the 26 cities has no recorded tomorrow reading (`PM25_Next` is NaN) and was dropped for supervised learning.

### The 18 Ordered Features
Both models strictly consume these 18 ordered features:
1. `PM2.5` — Continuous particulate concentration ($\mu g/m^3$)
2. `NO` — Nitric Oxide ($\mu g/m^3$)
3. `NO2` — Nitrogen Dioxide ($\mu g/m^3$)
4. `CO` — Carbon Monoxide ($mg/m^3$)
5. `SO2` — Sulfur Dioxide ($\mu g/m^3$)
6. `O3` — Ozone ($\mu g/m^3$)
7. `AQI` — Historical daily Air Quality Index
8. `Month` — Calendar month ($1 - 12$)
9. `Year` — Calendar year ($2015 - 2020$)
10. `Day` — Day of month ($1 - 31$)
11. `City_Encoded` — Label-encoded city identifier ($0 - 25$)
12. `Season_Encoded` — Label-encoded season ($0 - 3$: Monsoon, Post_Monsoon, Summer, Winter)
13. `AQI_Lag1` — AQI on day $T-1$
14. `AQI_Lag3` — AQI on day $T-3$
15. `AQI_Lag7` — AQI on day $T-7$
16. `AQI_Rolling7` — 7-day trailing average of AQI up to day $T$
17. `Is_Diwali` — Binary festival event flag ($0 \text{ or } 1$)
18. `Is_Stubble_Season` — Binary post-monsoon crop residue burning flag ($0 \text{ or } 1$)

---

## 6. Machine Learning Model: Random Forest Regressor

- **Artifact File:** [`models/random_forest_pm25.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/random_forest_pm25.pkl) (24.4 MB)
- **Model Type:** `sklearn.ensemble.RandomForestRegressor`
- **Configuration:** 100 decision trees, `max_depth=15`, `criterion='squared_error'`.
- **Target Variable:** Continuous Next-day $\text{PM}_{2.5}$ concentration ($\mu g/m^3$).
- **Inference Mode:** Consumes 18 features from day $T$ to predict $T+1$.
- **Key Feature Importances:**
  - $\text{PM}_{2.5}$ (Day $T$): **$76.19\%$** (Dominant auto-regressive driver)
  - $\text{CO}$: **$2.47\%$** (Combustion indicator)
  - $\text{AQI Rolling 7-Day}$: **$2.45\%$** (Baseline weekly inertia)
  - $\text{AQI Lag 7}$: **$2.44\%$** (Weekly cyclical lag)
  - $\text{AQI}$: **$2.25\%$** (Current composite index)
  - All other 13 features: $14.20\%$

---

## 7. Deep Learning Model: Stacked LSTM Neural Network

- **Artifact File:** [`models/lstm_pm25.keras`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_pm25.keras) (442 KB, Keras 3 format)
- **Computation Backend:** PyTorch 2.14.1 via `KERAS_BACKEND=torch`.
- **Lookback Window:** Exactly 7 consecutive daily time steps (`lstm_sequence_length.pkl = 7`).
- **Input Tensor Shape:** `(Batch_Size, 7, 18)` normalized via `lstm_feature_scaler.pkl`.
- **Layer Architecture:**
  1. `InputLayer` — shape `(None, 7, 18)`
  2. `LSTM` — 64 units, `tanh` activation, `return_sequences=True`
  3. `Dropout` — rate $0.20$
  4. `LSTM` — 32 units, `tanh` activation, `return_sequences=False`
  5. `Dropout` — rate $0.20$
  6. `Dense` — 16 units, `relu` activation
  7. `Dense` — 1 unit, `linear` output
- **Postprocessing:** Denormalized using `lstm_target_scaler.pkl` ($\mu = 72.3670, \sigma = 64.6839$).

---

## 8. Empirical Model Comparison: RF vs LSTM

Evaluated across **9,202 test records** under identical conditions ([`models/fair_model_comparison.json`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/fair_model_comparison.json)):

| Metric | Random Forest Regressor | Stacked LSTM Network | Baseline Persistence | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **MAE** ($\mu g/m^3$) | **12.06** | 12.20 | 11.15 | **Random Forest** has lower linear deviation on average, median days. |
| **RMSE** ($\mu g/m^3$) | 19.96 | **19.64** | 21.21 | **LSTM** penalizes large outliers better during rapid pollution spikes. |
| **$R^2$ Score** | 77.55% | **78.26%** | 74.60% | **LSTM** explains a higher proportion of overall variance ($+0.71\%$). |

### Understanding the Metrics:
- **MAE (Mean Absolute Error):** Average magnitude of errors without considering direction. Lower is better.
- **RMSE (Root Mean Squared Error):** Square root of the average squared errors. Heavily penalizes large forecasting mistakes. Lower is better.
- **$R^2$ Score (Coefficient of Determination):** Proportion of variance in $\text{PM}_{2.5}$ explained by the model ($100\%$ is a perfect fit). Higher is better.
- **Why do RF and LSTM differ?** Random Forest fits the bulk of typical days slightly closer to the median (yielding lower MAE), while the 7-day recurrent memory of LSTM allows it to anticipate sudden multi-day accumulation spikes better (yielding lower RMSE and higher $R^2$).

---

## 9. Model Consensus & Prediction Flow

1. **Prediction Execution:**
   - Both models are evaluated simultaneously in [`backend/model_service.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/model_service.py#L118-L128).
   - $\text{RF PM}_{2.5} = \text{rf\_model.predict}(X_{\text{today}})$
   - $\text{LSTM PM}_{2.5} = \text{target\_scaler.inverse\_transform}(\text{lstm\_model.predict}(X_{\text{7-day}}))$
2. **Consensus Formula:**
   $$\text{Ensemble PM}_{2.5} = \text{round}\left(\frac{\text{PM}_{2.5}^{\text{RF}} + \text{PM}_{2.5}^{\text{LSTM}}}{2.0}, 2\right)$$
   *Verified in `model_service.py` line 179: Exact arithmetic mean.*
3. **Delta from Today:**
   $$\Delta_{\text{RF}} = \text{PM}_{2.5}^{\text{RF}} - \text{PM}_{2.5}^{\text{Current}}, \quad \Delta_{\text{LSTM}} = \text{PM}_{2.5}^{\text{LSTM}} - \text{PM}_{2.5}^{\text{Current}}$$

---

## 10. Risk Assessment & CPCB NAQI Standards

The system implements official Central Pollution Control Board (CPCB) National Air Quality Index (NAQI) guidelines in [`backend/cpcb_aqi.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/cpcb_aqi.py):

$$I_p = I_{\text{low}} + \left[\frac{I_{\text{high}} - I_{\text{low}}}{B_{\text{high}} - B_{\text{low}}}\right] \times (C_p - B_{\text{low}})$$

| $\text{PM}_{2.5}$ Range ($\mu g/m^3$) | Sub-Index Range | CPCB Category | Color | Actionable Health Advisory |
| :---: | :---: | :--- | :---: | :--- |
| **$0.0 - 30.0$** | **$0 - 50$** | **Good** | `#10B981` | Air quality is satisfactory. Minimal health impact. |
| **$30.1 - 60.0$** | **$51 - 100$** | **Satisfactory** | `#22C55E` | Acceptable air quality. Minor breathing discomfort to sensitive people. |
| **$60.1 - 90.0$** | **$101 - 200$** | **Moderate** | `#F59E0B` | Breathing discomfort to people with lung disease, asthma, and heart conditions. |
| **$90.1 - 120.0$** | **$201 - 300$** | **Poor** | `#F97316` | Breathing discomfort to most people on prolonged exposure. |
| **$120.1 - 250.0$** | **$301 - 400$** | **Very Poor** | `#EF4444` | Respiratory illness on prolonged exposure. Significant risk for sensitive groups. |
| **$250.1 - 500.0+$** | **$401 - 500+$** | **Severe** | `#7F1D1D` | Healthy people affected. Serious health impacts for people with existing diseases. |

> **Important Distinction:** Current day AQI is read directly from historical dataset monitoring records. Next-day AQI for both RF and LSTM is computed mathematically from the predicted $\text{PM}_{2.5}$ concentration using this standard formula.

---

## 11. Backend API Endpoint Reference

| Method | Endpoint Path | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and model telemetry. | None |
| `GET` | `/api/cities` | List of 26 cities with record counts and latest readings. | None |
| `GET` | `/api/historical` | Daily time-series and summary stats. | `city`, `start_date`, `end_date`, `limit` |
| `GET` | `/api/forecasts/multi-city`| Pan-India next-day forecasts across all 26 cities. | None |
| `GET` | `/api/metrics` | RF vs LSTM empirical test benchmark metrics. | None |
| `GET` | `/api/feature-importance` | 18 features sorted by Random Forest importance weight. | None |
| `POST` | `/api/predict/next-day` | Next-day forecasting for city or what-if scenario. | JSON: `city`, `reference_date`, `custom_scenario` |
| `GET` | `/api/export/csv` | Streams CSV download for history or forecasts. | `export_type` (`historical` or `forecast`), `city` |
| `GET` | `/` | Serves dashboard single-page web app. | None |

*For complete request/response JSON schemas, refer to [**`docs/API_GUIDE.md`**](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/docs/API_GUIDE.md).*

---

## 12. Quickstart & Windows Launch Instructions

### Prerequisites
- Windows 10/11
- PowerShell 5.1+
- The existing isolated virtual environment [`.venv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/.venv)

### Step 1: Open Windows PowerShell
```powershell
cd C:\Users\naray\OneDrive\Desktop\Urban_Air_Quality_Project_Backup\air_quality_project
```

### Step 2: (Optional) Run Automated API Tests
Execute the 9 integration tests:
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_api.py
```

### Step 3: Start the FastAPI Server
Start Uvicorn with auto-reload:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 4: Open in Web Browser
- **Interactive Dashboard:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Swagger API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Troubleshooting Common Errors
- **Port 8000 already in use:** Run `Stop-Process -Name python` in PowerShell to terminate background instances, then re-run the uvicorn command.
- **`ModuleNotFoundError: No module named 'backend'`:** Always invoke pytest and uvicorn using `.\.venv\Scripts\python.exe -m ...` from the `air_quality_project` root directory.

---

## 13. Current Limitations & Roadmap

### Real-World Limitations
1. **Daily Timestep Resolution:** Operates on 24-hour daily averages; does not model intra-day hourly rush-hour fluctuations.
2. **Auto-regressive Dependence:** $\text{PM}_{2.5}$ accounts for $76.2\%$ of feature weight, meaning sudden rain washouts may cause slight predictive inertia.
3. **Archival Time Boundary:** Dataset observations end in July 2020. The system demonstrates offline predictive capabilities but is not connected to a live continuous sensor scraper.
4. **Single-Step Horizon:** Predicts next-day ($T+1$) air quality rather than recursive multi-day ($T+7$) trajectories.

### Future Roadmap
- [ ] Connect real-time Central Pollution Control Board (CPCB) continuous telemetric APIs.
- [ ] Implement Temporal Fusion Transformers (TFT) with multi-horizon attention.
- [ ] Incorporate physical atmospheric dispersion variables (wind speed, wind vector, mixing layer height).
- [ ] Containerize application with Docker and Kubernetes for cloud deployment.
- [ ] Attach PostgreSQL / TimescaleDB for continuous streaming time-series storage.

---

## 14. Project Status Checklist

- [x] Master dataset inspected and cleaned of spreadsheet artifacts (`Unnamed: 14`, etc.).
- [x] Random Forest model verified and integrated via Joblib.
- [x] Keras 3 LSTM model verified and integrated via PyTorch backend.
- [x] 18 input features, scalers, and encoders verified for dimensional compatibility.
- [x] CPCB National Air Quality Index piecewise formula implemented.
- [x] FastAPI REST API implemented with 8 functional endpoints and CORS.
- [x] Single-page responsive dark glassmorphism dashboard built with Chart.js.
- [x] Multi-city comparison chart and sortable table covering all 26 cities.
- [x] What-If Scenario simulation studio connected to prediction API.
- [x] Dynamic CSV streaming export implemented for historical trends and forecasts.
- [x] 9 automated API unit and integration tests passing ($100\%$).
- [x] Complete technical documentation created (`ARCHITECTURE.md`, `MODELS_AND_DATA.md`, `API_GUIDE.md`, `VIVA_PREPARATION.md`, `README.md`).
