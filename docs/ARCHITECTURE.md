# AeroScope AI: Architecture & Data Flow Documentation

This document describes the end-to-end software architecture, data pipelines, and predictive workflows of the **Urban Air Quality Pattern and Risk Analyzer**.

---

## 1. System Architecture Overview

The application is structured into a decoupled, three-tier modular architecture:
1. **Presentation Layer (Frontend):** Vanilla HTML5, modern CSS3 (glassmorphic dark design system), vanilla JavaScript (ES6+), and Chart.js v4.4.1.
2. **Application & API Layer (Backend):** Python 3.13, FastAPI web framework, and Uvicorn ASGI server with REST endpoints and dynamic streaming.
3. **Data & Inference Layer (Engine):** Pandas and NumPy data pipelines coupled with pre-trained Scikit-Learn (`RandomForestRegressor`) and Keras 3 (`LSTM` with PyTorch runtime).

```mermaid
graph TD
    User([User / Web Browser]) -->|HTTP / REST| API[FastAPI Server - backend/main.py]
    
    subgraph Frontend [Presentation Layer - frontend/]
        HTML[index.html]
        CSS[styles.css]
        JS[app.js - State & Chart Controllers]
        ChartJS[Chart.js 4.4.1 Engine]
    end

    subgraph Backend [Application Services - backend/]
        API --> DS[DataService - data_service.py]
        API --> MS[ModelService - model_service.py]
        API --> CPCB[CPCB Engine - cpcb_aqi.py]
    end

    subgraph Storage [Data & Artifact Storage]
        CSV[(processed_air_quality.csv)]
        RF_Model[(random_forest_pm25.pkl)]
        LSTM_Model[(lstm_pm25.keras)]
        Scalers[(Scalers & Encoders .pkl)]
        Metrics[(fair_model_comparison.json)]
    end

    DS --> CSV
    MS --> RF_Model
    MS --> LSTM_Model
    MS --> Scalers
    MS --> Metrics
    MS -.-> DS
    MS --> CPCB
    JS -->|Fetch API| API
```

---

## 2. End-to-End Prediction Pipeline

The core task of this platform is **Next-Day $\text{PM}_{2.5}$ Concentration Forecasting** ($T+1$) and corresponding **Central Pollution Control Board (CPCB) Air Quality Index Risk Categorization**.

The application supports two primary predictive modes:
1. **Historical Lookback Mode (Standard):** Uses authentic sequential observations from the master dataset up to a chosen reference date.
2. **What-If Emission Simulation Mode:** Allows users to adjust pollutant concentrations and event conditions (Diwali, Stubble Burning) to observe real-time predictive shifts.

### Detailed Prediction Pipeline Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Dashboard
    participant API as FastAPI (/api/predict/next-day)
    participant DS as DataService
    participant MS as ModelService
    participant CPCB as CPCB NAQI Engine

    User->>API: POST { city: "Delhi", reference_date: "2020-07-01" }
    API->>MS: predict_next_day_city("Delhi", "2020-07-01")
    MS->>DS: get_recent_sequence("Delhi", target_date, seq_len=7)
    DS-->>MS: 7-Day DataFrame (T-6 to T)

    Note over MS: Pipeline A: Random Forest (Day T)
    MS->>MS: Extract row T (18 tabular features)
    MS->>MS: rf_model.predict(X_today) -> PM25_RF

    Note over MS: Pipeline B: Stacked LSTM (7-Day Lookback)
    MS->>MS: Extract 7x18 matrix (T-6 .. T)
    MS->>MS: lstm_feature_scaler.transform(matrix)
    MS->>MS: lstm_model.predict(shape [1, 7, 18]) -> scaled_pred
    MS->>MS: lstm_target_scaler.inverse_transform(scaled_pred) -> PM25_LSTM

    Note over MS: Pipeline C: Consensus & CPCB Scoring
    MS->>MS: Consensus = round((PM25_RF + PM25_LSTM) / 2.0, 2)
    MS->>CPCB: calculate_pm25_subindex(PM25_RF)
    CPCB-->>MS: (rf_aqi, rf_category, rf_color, rf_advisory)
    MS->>CPCB: calculate_pm25_subindex(PM25_LSTM)
    CPCB-->>MS: (lstm_aqi, lstm_category, lstm_color, lstm_advisory)

    MS-->>API: Combined Prediction Payload (JSON)
    API-->>User: HTTP 200 OK Response
    Note over User: Dashboard updates KPI cards, deltas & 7-day table
```

---

## 3. Data Transformation & Inference Subsystems

### A. Random Forest Inference Subsystem
- **Source Code Location:** [`backend/model_service.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/model_service.py#L94-L120)
- **Input Representation:** 1-dimensional tabular vector of **18 features** representing day $T$:
  `['PM2.5', 'NO', 'NO2', 'CO', 'SO2', 'O3', 'AQI', 'Month', 'Year', 'Day', 'City_Encoded', 'Season_Encoded', 'AQI_Lag1', 'AQI_Lag3', 'AQI_Lag7', 'AQI_Rolling7', 'Is_Diwali', 'Is_Stubble_Season']`
- **Execution:** Direct CPU-bound decision tree evaluation across 100 ensemble estimators (`max_depth=15`).
- **Output:** Scalar predicted next-day $\text{PM}_{2.5}$ in $\mu g/m^3$, bounded below by $0.0$.

### B. Stacked LSTM Inference Subsystem
- **Source Code Location:** [`backend/model_service.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/model_service.py#L121-L130)
- **Input Representation:** 3-dimensional tensor of shape `(1, 7, 18)` (batch size 1, 7 consecutive daily time steps, 18 ordered features).
- **Preprocessing:** Normalized using [`models/lstm_feature_scaler.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_feature_scaler.pkl) (`StandardScaler` fitted on training split).
  $$X_{\text{scaled}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
- **Execution:** Forward propagation through Keras 3 running on PyTorch CPU backend:
  1. `InputLayer`: `(None, 7, 18)`
  2. `LSTM`: 64 units, `tanh` activation, `return_sequences=True`
  3. `Dropout`: $0.20$ rate
  4. `LSTM`: 32 units, `tanh` activation, `return_sequences=False`
  5. `Dropout`: $0.20$ rate
  6. `Dense`: 16 units, `relu` activation
  7. `Dense`: 1 unit, `linear` activation
- **Postprocessing:** Inverse transformation using [`models/lstm_target_scaler.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_target_scaler.pkl) (`StandardScaler`, $\mu = 72.3670$, $\sigma = 64.6839$):
  $$\text{PM}_{2.5}^{\text{pred}} = y_{\text{scaled}} \times \sigma + \mu$$

### C. Model Consensus Calculation
- **Source Code Location:** [`backend/model_service.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/model_service.py#L179)
- **Exact Implemented Formula:** Unweighted arithmetic mean:
  $$\text{Ensemble PM}_{2.5} = \text{round}\left(\frac{\text{PM}_{2.5}^{\text{RF}} + \text{PM}_{2.5}^{\text{LSTM}}}{2.0}, 2\right)$$
- **Agreement Spread:**
  $$\text{Spread} = \left|\text{PM}_{2.5}^{\text{RF}} - \text{PM}_{2.5}^{\text{LSTM}}\right|$$

### D. Central Pollution Control Board (CPCB) NAQI Calculation
- **Source Code Location:** [`backend/cpcb_aqi.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/cpcb_aqi.py#L19-L38)
- **Mathematical Specification:** Standard piecewise linear interpolation:
  $$I_p = I_{\text{low}} + \left[\frac{I_{\text{high}} - I_{\text{low}}}{B_{\text{high}} - B_{\text{low}}}\right] \times (C_p - B_{\text{low}})$$
- **Breakpoints Implemented:**
  - $0.0 \le \text{PM}_{2.5} \le 30.0 \implies \text{AQI } [0, 50]$ (**Good**, `#10B981`)
  - $30.1 \le \text{PM}_{2.5} \le 60.0 \implies \text{AQI } [51, 100]$ (**Satisfactory**, `#22C55E`)
  - $60.1 \le \text{PM}_{2.5} \le 90.0 \implies \text{AQI } [101, 200]$ (**Moderate**, `#F59E0B`)
  - $90.1 \le \text{PM}_{2.5} \le 120.0 \implies \text{AQI } [201, 300]$ (**Poor**, `#F97316`)
  - $120.1 \le \text{PM}_{2.5} \le 250.0 \implies \text{AQI } [301, 400]$ (**Very Poor**, `#EF4444`)
  - $250.1 \le \text{PM}_{2.5} \le 500.0 \implies \text{AQI } [401, 500]$ (**Severe**, `#7F1D1D`)

---

## 4. Frontend State & Visualization Subsystems

The dashboard client operates as a single-page application (SPA) with zero external JavaScript framework dependencies except **Chart.js 4.4.1**:

```
State (frontend/js/app.js)
├── currentCity: "Delhi" (dynamic selector)
├── startDate / endDate: YYYY-MM-DD or null (presets: 30D, 180D, 365D, Full)
├── activeTab: "overview" | "trends" | "multicity" | "models" | "simulator"
├── historyData: Cached records & statistics from /api/historical
├── currentPrediction: Dual-model output from /api/predict/next-day
├── multiCityData: 26-city forecast array from /api/forecasts/multi-city
└── charts: { historical, pollutants, multiCity, featureImportance, modelMetrics }
```

### Chart.js Lifecycle Management
- When a user changes city or date filters, existing Chart.js instances are safely destroyed via `.destroy()` before instantiating replacement canvas renderers to prevent memory leaks and ghost canvas artifacts.
- **Historical Trajectory Canvas:** Combines daily $\text{PM}_{2.5}$ area fill with a dynamic 7-day rolling average spline and secondary y-axis for recorded AQI.
- **Multi-City Bar Canvas:** Grouped horizontal and vertical categorical bars displaying Current vs RF vs LSTM across all 26 cities.
