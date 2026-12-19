# AeroScope AI: REST API Reference Guide

This document describes all available REST API endpoints implemented in [`backend/main.py`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/backend/main.py).

- **Base URL:** `http://127.0.0.1:8000`
- **Interactive Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **OpenAPI JSON Schema:** [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

---

## 1. System Health & Telemetry

### `GET /api/health`
Verifies backend operational status, confirms model loading in memory, and provides dataset coverage statistics.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/health"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "status": "healthy",
    "models_loaded": {
      "random_forest": true,
      "lstm": true
    },
    "dataset_records": 29349,
    "total_cities": 26,
    "historical_data_range": "2015-01-08 to 2020-07-01",
    "disclaimer": "All baseline observations reflect historical air quality records up to July 2020. Forecasts simulate next-day air quality trajectories based on verified machine learning and deep learning models."
  }
  ```

---

## 2. City Directory & Metadata

### `GET /api/cities`
Returns an array of all 26 supported Indian urban centers with their historical record counts, date boundaries, and latest recorded observations.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/cities"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "cities": [
      {
        "city": "Ahmedabad",
        "total_records": 2002,
        "min_date": "2015-01-08",
        "max_date": "2020-07-01",
        "latest_date": "2020-07-01",
        "latest_pm25": 37.63,
        "latest_aqi": 119,
        "latest_bucket": "Moderate",
        "season": "Monsoon"
      },
      {
        "city": "Delhi",
        "total_records": 2002,
        "min_date": "2015-01-08",
        "max_date": "2020-07-01",
        "latest_date": "2020-07-01",
        "latest_pm25": 54.01,
        "latest_aqi": 101,
        "latest_bucket": "Moderate",
        "season": "Monsoon"
      }
    ]
  }
  ```

---

## 3. Historical Daily Time Series

### `GET /api/historical`
Retrieves daily historical records for a specified city with optional start and end date filtering and statistical aggregations.

- **Query Parameters:**
  - `city` (string, required): Exact city name (e.g. `Delhi`, `Mumbai`, `Bengaluru`).
  - `start_date` (string, optional): ISO date filter `YYYY-MM-DD`.
  - `end_date` (string, optional): ISO date filter `YYYY-MM-DD`.
  - `limit` (integer, optional, default: `1000`): Maximum daily points to return for responsive chart rendering.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/historical?city=Delhi&limit=2"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "city": "Delhi",
    "count": 2,
    "total_in_range": 2002,
    "stats": {
      "avg_pm25": 117.2,
      "max_pm25": 685.33,
      "min_pm25": 10.05,
      "avg_aqi": 259.5,
      "max_aqi": 796,
      "min_aqi": 29,
      "dominant_bucket": "Very Poor"
    },
    "records": [
      {
        "date": "2020-06-30",
        "pm25": 39.8,
        "no": 6.84,
        "no2": 21.41,
        "nox": 16.74,
        "co": 0.77,
        "so2": 11.44,
        "o3": 41.04,
        "benzene": 1.76,
        "toluene": 7.39,
        "aqi": 112,
        "aqi_bucket": "Moderate",
        "season": "Monsoon"
      },
      {
        "date": "2020-07-01",
        "pm25": 54.01,
        "no": 7.11,
        "no2": 25.57,
        "nox": 19.39,
        "co": 0.73,
        "so2": 11.65,
        "o3": 48.03,
        "benzene": 1.6,
        "toluene": 6.77,
        "aqi": 101,
        "aqi_bucket": "Moderate",
        "season": "Monsoon"
      }
    ]
  }
  ```
- **Error Cases:**
  - `404 Not Found`: If `city` is not found in the dataset.

---

## 4. Pan-India Multi-City Forecasts

### `GET /api/forecasts/multi-city`
Simultaneously runs next-day $\text{PM}_{2.5}$ predictions across all 26 cities comparing Random Forest, Stacked LSTM, and current baseline readings.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/forecasts/multi-city"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "count": 26,
    "forecasts": [
      {
        "city": "Ahmedabad",
        "reference_date": "2020-07-01",
        "forecast_date": "2020-07-02",
        "current_pm25": 37.63,
        "current_aqi": 119,
        "current_bucket": "Moderate",
        "rf_pm25": 39.0,
        "rf_aqi": 65,
        "rf_category": "Satisfactory",
        "rf_color": "#22C55E",
        "lstm_pm25": 37.33,
        "lstm_aqi": 62,
        "lstm_category": "Satisfactory",
        "lstm_color": "#22C55E",
        "ensemble_pm25": 38.16
      },
      {
        "city": "Delhi",
        "reference_date": "2020-07-01",
        "forecast_date": "2020-07-02",
        "current_pm25": 54.01,
        "current_aqi": 101,
        "current_bucket": "Moderate",
        "rf_pm25": 63.18,
        "rf_aqi": 111,
        "rf_category": "Moderate",
        "rf_color": "#F59E0B",
        "lstm_pm25": 46.47,
        "lstm_aqi": 77,
        "lstm_category": "Satisfactory",
        "lstm_color": "#22C55E",
        "ensemble_pm25": 54.83
      }
    ]
  }
  ```

---

## 5. Model Evaluation Metrics

### `GET /api/metrics`
Returns empirical validation metrics and benchmark comparisons between Random Forest and Stacked LSTM on 9,202 test records.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/metrics"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "evaluation_metrics": {
      "model": "RandomForestRegressor",
      "target": "Next-day PM2.5",
      "features_count": 18,
      "test_records": 9263,
      "mae": 12.0602,
      "rmse": 20.0313,
      "r2": 0.7734,
      "baseline_mae": 11.1515,
      "baseline_rmse": 21.2064,
      "baseline_r2": 0.7460
    },
    "fair_comparison": {
      "test_records": 9202,
      "random_forest": {
        "mae": 12.0597,
        "rmse": 19.9564,
        "r2": 0.7755
      },
      "lstm": {
        "mae": 12.2046,
        "rmse": 19.6386,
        "r2": 0.7826
      }
    }
  }
  ```

---

## 6. Feature Importance Weights

### `GET /api/feature-importance`
Returns the 18 model features ranked descending by their Random Forest feature importance weights.

- **Request:**
  ```bash
  curl -X GET "http://127.0.0.1:8000/api/feature-importance"
  ```
- **Response (`200 OK`):**
  ```json
  {
    "features": [
      { "feature": "PM2.5", "importance": 76.19, "raw_importance": 0.761891 },
      { "feature": "CO", "importance": 2.47, "raw_importance": 0.024747 },
      { "feature": "AQI_Rolling7", "importance": 2.45, "raw_importance": 0.024458 },
      { "feature": "AQI_Lag7", "importance": 2.44, "raw_importance": 0.024356 },
      { "feature": "AQI", "importance": 2.25, "raw_importance": 0.022493 },
      { "feature": "NO", "importance": 2.05, "raw_importance": 0.020462 },
      { "feature": "AQI_Lag1", "importance": 1.97, "raw_importance": 0.019729 },
      { "feature": "AQI_Lag3", "importance": 1.85, "raw_importance": 0.018517 },
      { "feature": "SO2", "importance": 1.77, "raw_importance": 0.017706 },
      { "feature": "O3", "importance": 1.62, "raw_importance": 0.016223 },
      { "feature": "NO2", "importance": 1.56, "raw_importance": 0.015568 },
      { "feature": "Day", "importance": 1.07, "raw_importance": 0.010701 },
      { "feature": "Month", "importance": 0.65, "raw_importance": 0.006543 },
      { "feature": "City_Encoded", "importance": 0.63, "raw_importance": 0.006288 },
      { "feature": "Season_Encoded", "importance": 0.44, "raw_importance": 0.004415 },
      { "feature": "Year", "importance": 0.35, "raw_importance": 0.003465 },
      { "feature": "Is_Diwali", "importance": 0.18, "raw_importance": 0.001764 },
      { "feature": "Is_Stubble_Season", "importance": 0.07, "raw_importance": 0.000675 }
    ]
  }
  ```

---

## 7. Dual-Model Next-Day Prediction

### `POST /api/predict/next-day`
Executes next-day forecasting for a city using its authentic 7-day lookback sequence or custom simulated scenario features.

#### A. Mode 1: Historical Lookback Sequence
- **Request Body:**
  ```json
  {
    "city": "Delhi",
    "reference_date": "2020-07-01"
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "city": "Delhi",
    "reference_date": "2020-07-01",
    "forecast_date": "2020-07-02",
    "mode": "historical_lookback",
    "current_observation": {
      "date": "2020-07-01",
      "pm25": 54.01,
      "aqi": 101,
      "bucket": "Moderate"
    },
    "random_forest": {
      "predicted_pm25": 63.18,
      "predicted_aqi": 111,
      "category": "Moderate",
      "color": "#F59E0B",
      "health_advisory": "Breathing discomfort to people with lung disease, asthma, and heart conditions.",
      "delta_from_today": 9.17
    },
    "lstm": {
      "predicted_pm25": 46.47,
      "predicted_aqi": 77,
      "category": "Satisfactory",
      "color": "#22C55E",
      "health_advisory": "Acceptable air quality. Minor breathing discomfort to sensitive people.",
      "delta_from_today": -7.54
    },
    "ensemble_average_pm25": 54.83,
    "lookback_history": [
      { "date": "2020-06-25", "pm25": 38.65, "aqi": 128, "bucket": "Moderate" },
      { "date": "2020-06-26", "pm25": 40.21, "aqi": 115, "bucket": "Moderate" },
      { "date": "2020-06-27", "pm25": 34.56, "aqi": 110, "bucket": "Moderate" },
      { "date": "2020-06-28", "pm25": 42.18, "aqi": 118, "bucket": "Moderate" },
      { "date": "2020-06-29", "pm25": 45.9, "aqi": 122, "bucket": "Moderate" },
      { "date": "2020-06-30", "pm25": 39.8, "aqi": 112, "bucket": "Moderate" },
      { "date": "2020-07-01", "pm25": 54.01, "aqi": 101, "bucket": "Moderate" }
    ]
  }
  ```

#### B. Mode 2: Custom What-If Simulation
- **Request Body:**
  ```json
  {
    "city": "Delhi",
    "custom_scenario": {
      "PM2.5": 85.0,
      "NO": 25.0,
      "NO2": 45.0,
      "CO": 3.5,
      "SO2": 22.0,
      "O3": 40.0,
      "AQI": 180,
      "Month": 11,
      "Year": 2020,
      "Day": 5,
      "City_Encoded": 10,
      "Season_Encoded": 3,
      "AQI_Lag1": 170.0,
      "AQI_Lag3": 160.0,
      "AQI_Lag7": 150.0,
      "AQI_Rolling7": 165.0,
      "Is_Diwali": 1,
      "Is_Stubble_Season": 1
    }
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "scenario_inputs": { "...": "..." },
    "city": "Delhi",
    "mode": "custom_scenario",
    "random_forest": {
      "predicted_pm25": 92.4,
      "predicted_aqi": 208,
      "category": "Poor",
      "color": "#F97316",
      "health_advisory": "Breathing discomfort to most people on prolonged exposure."
    },
    "lstm": {
      "predicted_pm25": 89.15,
      "predicted_aqi": 197,
      "category": "Moderate",
      "color": "#F59E0B",
      "health_advisory": "Breathing discomfort to people with lung disease, asthma, and heart conditions."
    },
    "ensemble_pm25": 90.78
  }
  ```

---

## 8. CSV Streaming Export

### `GET /api/export/csv`
Streams real-time CSV data directly to the client browser with appropriate `Content-Disposition: attachment` headers.

- **Query Parameters:**
  - `export_type` (string, required): `'historical'` or `'forecast'`.
  - `city` (string, required if `export_type=historical`): City name.
  - `start_date` (string, optional): Start date filter.
  - `end_date` (string, optional): End date filter.

- **Examples:**
  ```bash
  # Export city history
  curl -O "http://127.0.0.1:8000/api/export/csv?export_type=historical&city=Delhi"

  # Export multi-city forecast matrix
  curl -O "http://127.0.0.1:8000/api/export/csv?export_type=forecast"
  ```
- **Response Headers:**
  - `Content-Type: text/csv; charset=utf-8`
  - `Content-Disposition: attachment; filename=Delhi_air_quality_historical.csv`
