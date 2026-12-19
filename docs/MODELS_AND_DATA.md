# AeroScope AI: Datasets, Features & Machine Learning Models

This document provides complete technical specifications for all datasets, engineered features, model binaries, scalers, and empirical evaluation metrics used in the project.

---

## 1. Master Datasets Documentation

The project workspace contains 5 CSV files located in [`air_quality_project/`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project):

| Filename | Dimensions | Date Range | Missing Values | Role & Description |
| :--- | :---: | :---: | :---: | :--- |
| [`processed_air_quality.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/processed_air_quality.csv) | `29,349 × 31` | 2015-01-08 to 2020-07-01 (2,002 days) | • `PM25_Next`: 26 NaNs<br>• `Bucket_Next`: 26 NaNs<br>• `Unnamed: 14`: 29,349 NaNs<br>• `MEDIAN VALUES`: 29,346 NaNs<br>• `Unnamed: 16`: 29,346 NaNs | **Master Historical Time-Series Dataset.** Contains continuous daily air quality readings across 26 Indian cities. The 26 NaNs in `PM25_Next` correspond exactly to the terminal day (`2020-07-01`) for each city. |
| [`model_dataset.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/model_dataset.csv) | `29,323 × 31` | 2015-01-08 to 2020-06-30 (2,001 days) | • `Unnamed: 14`: 29,323 NaNs<br>• `MEDIAN VALUES`: 29,320 NaNs<br>• `Unnamed: 16`: 29,320 NaNs<br>• **Operational Columns: 0 NaNs** | **Supervised Training Dataset.** Exactly 26 rows fewer than `processed_air_quality.csv` because the terminal date `2020-07-01` was dropped for each city where target $T+1$ was unrecorded. |
| [`X_features.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/X_features.csv) | `29,323 × 18` | Aligned with `model_dataset.csv` | **0 NaNs (Complete)** | Pre-extracted matrix of the 18 engineered features used for model training. |
| [`y_pm25.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/y_pm25.csv) | `29,323 × 1` | Aligned with `model_dataset.csv` | **0 NaNs (Complete)** | Continuous regression target: Next-day $\text{PM}_{2.5}$ concentration ($\mu g/m^3$). |
| [`y_class.csv`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/y_class.csv) | `29,323 × 1` | Aligned with `model_dataset.csv` | **0 NaNs (Complete)** | Categorical target: Encoded next-day AQI category (integers 0 to 5). |

---

## 2. Comprehensive Data Dictionary (All 31 Columns)

| Column Name | Data Type | Units / Range | Operational Role | Description |
| :--- | :--- | :--- | :--- | :--- |
| `City` | `object` (string) | 26 Cities | Identifier | Name of the urban monitoring station / metropolitan area. |
| `DATE` | `object` (YYYY-MM-DD) | 2015-01-08 to 2020-07-01 | Temporal Index | Daily observation timestamp. |
| `PM2.5` | `float64` | $0.04 - 949.99 \ \mu g/m^3$ | Core Predictor | Fine particulate matter (aerodynamic diameter $\le 2.5 \ \mu m$). |
| `NO` | `float64` | $0.02 - 390.68 \ \mu g/m^3$ | Atmospheric Gas | Nitric Oxide concentration. |
| `NO2` | `float64` | $0.01 - 362.21 \ \mu g/m^3$ | Atmospheric Gas | Nitrogen Dioxide concentration. |
| `Nox` | `float64` | $0.00 - 467.63 \ \text{ppb}$ | Atmospheric Gas | Total nitrogen oxides. |
| `CO` | `float64` | $0.00 - 175.81 \ \text{mg}/m^3$ | Atmospheric Gas | Carbon Monoxide concentration. |
| `SO2` | `float64` | $0.01 - 193.86 \ \mu g/m^3$ | Atmospheric Gas | Sulfur Dioxide concentration. |
| `O3` | `float64` | $0.01 - 257.73 \ \mu g/m^3$ | Atmospheric Gas | Ground-level Ozone concentration. |
| `BENZENE` | `float64` | $0.00 - 455.03 \ \mu g/m^3$ | VOC Chemical | Volatile organic compound: Benzene. |
| `TOLUENE` | `float64` | $0.00 - 454.85 \ \mu g/m^3$ | VOC Chemical | Volatile organic compound: Toluene. |
| `AQI` | `int64` | $13 - 2,049$ | Recorded Metric | Daily Air Quality Index recorded in historical records. |
| `AQI_Bucket` | `object` (string) | 6 Categories | Classification | Good, Satisfactory, Moderate, Poor, Very Poor, Severe. |
| `SEASON` | `object` (string) | 4 Seasons | Meteorological | Monsoon, Summer, Winter, Post_Monsoon. |
| `Year` | `int64` | $2015 - 2020$ | Feature Engine | Calendar year extracted from `DATE`. |
| `Month` | `int64` | $1 - 12$ | Feature Engine | Calendar month (captures annual seasonal cycles). |
| `Day` | `int64` | $1 - 31$ | Feature Engine | Day of the month. |
| `Is_Diwali` | `int64` | $0 \text{ or } 1$ | Event Flag | $1$ if date falls within Diwali festival week (firework emissions). |
| `Is_Stubble_Season` | `int64` | $0 \text{ or } 1$ | Event Flag | $1$ if date falls within agricultural crop residue burning months (Oct–Nov). |
| `AQI_Lag1` | `float64` | $13.0 - 2,049.0$ | Lag Feature | Previous day's AQI ($T-1$). |
| `AQI_Lag3` | `float64` | $13.0 - 2,049.0$ | Lag Feature | AQI recorded 3 days prior ($T-3$). |
| `AQI_Lag7` | `float64` | $13.0 - 2,049.0$ | Lag Feature | AQI recorded 7 days prior ($T-7$). |
| `AQI_Rolling7` | `float64` | $13.0 - 1,850.0$ | Moving Average | 7-day trailing moving average of AQI up to day $T$. |
| `City_Encoded` | `int64` | $0 - 25$ | Encoded Feature | Numerical city index generated by `LabelEncoder`. |
| `Season_Encoded` | `int64` | $0 - 3$ | Encoded Feature | Numerical season index generated by `LabelEncoder`. |
| `Bucket_Encoded` | `int64` | $0 - 5$ | Encoded Feature | Numerical AQI category index generated by `LabelEncoder`. |
| `PM25_Next` | `float64` | $0.04 - 949.99 \ \mu g/m^3$ | **Regression Target** | Target value: Actual $\text{PM}_{2.5}$ recorded on day $T+1$. |
| `Bucket_Next` | `float64/int64` | $0 - 5$ | **Class Target** | Target value: Actual AQI bucket recorded on day $T+1$. |
| `Unnamed: 14` | `float64` | `NaN` (100%) | Spreadsheet Artifact | Empty column from source Excel export; dropped in data loader. |
| `MEDIAN VALUES`| `object` | 3 rows populated | Spreadsheet Artifact | Stray Excel note column; dropped in data loader. |
| `Unnamed: 16` | `float64` | 3 rows populated | Spreadsheet Artifact | Stray Excel note column; dropped in data loader. |

---

## 3. The 18 Ordered Operational Features

Both the **Random Forest Regressor** and the **Stacked LSTM Neural Network** require an input representation composed of the exact same 18 features in sequential order:

```python
ORDERED_FEATURES = [
    'PM2.5',             # 1. Continuous pollutant (ug/m3)
    'NO',                # 2. Continuous pollutant (ug/m3)
    'NO2',               # 3. Continuous pollutant (ug/m3)
    'CO',                # 4. Continuous pollutant (mg/m3)
    'SO2',               # 5. Continuous pollutant (ug/m3)
    'O3',                # 6. Continuous pollutant (ug/m3)
    'AQI',               # 7. Discrete composite index
    'Month',             # 8. Calendar month (1-12)
    'Year',              # 9. Calendar year (2015-2020)
    'Day',               # 10. Calendar day (1-31)
    'City_Encoded',      # 11. Label-encoded city (0-25)
    'Season_Encoded',    # 12. Label-encoded season (0-3)
    'AQI_Lag1',          # 13. Lagged AQI (T-1)
    'AQI_Lag3',          # 14. Lagged AQI (T-3)
    'AQI_Lag7',          # 15. Lagged AQI (T-7)
    'AQI_Rolling7',      # 16. 7-day rolling mean AQI
    'Is_Diwali',         # 17. Binary indicator (0/1)
    'Is_Stubble_Season'  # 18. Binary indicator (0/1)
]
```

### Label Encoders Mapping
- **`le_city.pkl` (26 Cities):**
  Ahmedabad: 0, Aizawl: 1, Amaravati: 2, Amritsar: 3, Bengaluru: 4, Bhopal: 5, Brajrajnagar: 6, Chandigarh: 7, Chennai: 8, Coimbatore: 9, Delhi: 10, Ernakulam: 11, Gurugram: 12, Guwahati: 13, Hyderabad: 14, Jaipur: 15, Jorapokhar: 16, Kochi: 17, Kolkata: 18, Lucknow: 19, Mumbai: 20, Patna: 21, Shillong: 22, Talcher: 23, Thiruvananthapuram: 24, Visakhapatnam: 25.
- **`le_season.pkl` (4 Seasons):**
  Monsoon: 0, Post_Monsoon: 1, Summer: 2, Winter: 3.
- **`le_bucket.pkl` (6 AQI Buckets):**
  Good: 0, Moderate: 1, Poor: 2, Satisfactory: 3, Severe: 4, Very Poor: 5.

---

## 4. Model Artifacts Directory Inventory

| File Path | Size | Deserializer | Required for Live Inference? | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| [`models/random_forest_pm25.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/random_forest_pm25.pkl) | 24.4 MB | `joblib.load()` | **YES** | Pre-trained `RandomForestRegressor` (100 trees). |
| [`models/lstm_pm25.keras`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_pm25.keras) | 442 KB | `keras.models.load_model()` | **YES** | Keras 3 ZIP bundle containing architecture and H5 weights. |
| [`models/lstm_feature_scaler.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_feature_scaler.pkl) | 1,047 B | `joblib.load()` | **YES** | `StandardScaler` fitted on the 18 input features. |
| [`models/lstm_target_scaler.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_target_scaler.pkl) | 623 B | `joblib.load()` | **YES** | `StandardScaler` fitted on `PM25_Next` ($\mu=72.37, \sigma=64.68$). |
| [`models/lstm_sequence_length.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_sequence_length.pkl) | 5 B | `joblib.load()` | **YES** | Integer lookback length constant (`7`). |
| [`models/lstm_features.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/lstm_features.pkl) | 190 B | `joblib.load()` | **YES** | Ordered list of 18 feature names for LSTM input. |
| [`models/features_list.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/features_list.pkl) | 190 B | `joblib.load()` | **YES** | Ordered list of 18 feature names for Random Forest input. |
| [`le_city.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/le_city.pkl) | 538 B | `joblib.load()` | **YES** | Scikit-Learn `LabelEncoder` for city mapping. |
| [`le_season.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/le_season.pkl) | 286 B | `joblib.load()` | **YES** | Scikit-Learn `LabelEncoder` for season mapping. |
| [`le_bucket.pkl`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/le_bucket.pkl) | 304 B | `joblib.load()` | NO (Reference) | Scikit-Learn `LabelEncoder` for historical AQI categories. |
| [`models/evaluation_metrics.json`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/evaluation_metrics.json) | 334 B | `json.load()` | NO (Telemetry) | Saved performance metrics of Random Forest. |
| [`models/fair_model_comparison.json`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/fair_model_comparison.json) | 285 B | `json.load()` | NO (Telemetry) | Side-by-side benchmark comparison on 9,202 test records. |

---

## 5. Model Architecture & Hyperparameters

### Model 1: Random Forest Regressor
- **Architecture:** Ensemble of 100 decorrelated decision trees.
- **Max Depth:** `15` levels (prevents tree overfitting while maintaining non-linear capture).
- **Criterion:** `squared_error` (Mean Squared Error minimization).
- **Inference Complexity:** $\mathcal{O}(N_{\text{trees}} \times \text{depth}) = \mathcal{O}(100 \times 15)$ per sample ($\le 2 \text{ ms}$).
- **Feature Importance Ranking (Gini Impurity Decrease):**
  1. `PM2.5`: **76.19%** (Primary auto-regressive signal)
  2. `CO`: **2.47%** (Direct combustion indicator)
  3. `AQI_Rolling7`: **2.45%** (Weekly baseline momentum)
  4. `AQI_Lag7`: **2.44%** (Weekly cyclical lag)
  5. `AQI`: **2.25%** (Current composite index)
  6. `NO`: **2.05%** (Traffic emission)
  7. `AQI_Lag1`: **1.97%** (Immediate previous day)
  8. `AQI_Lag3`: **1.85%** (Multi-day decay)
  9. `SO2`: **1.77%** (Industrial emission)
  10. `O3`: **1.62%** (Photochemical secondary pollutant)
  11. `NO2`: **1.56%** (Thermal power/combustion)
  12. `Day`: **1.07%** (Calendar monthly progression)
  13. `Month`: **0.65%** (Seasonal climate variation)
  14. `City_Encoded`: **0.63%** (Geographical baseline offset)
  15. `Season_Encoded`: **0.44%** (Macro monsoon/winter cycle)
  16. `Year`: **0.35%** (Multi-year emission trend)
  17. `Is_Diwali`: **0.18%** (Short episodic spike)
  18. `Is_Stubble_Season`: **0.07%** (Regional seasonal burning)

### Model 2: Stacked LSTM Neural Network
- **Framework:** Keras 3.15.1 running with PyTorch 2.14.1 backend.
- **Input Dimension:** Tensor of shape `(Batch_Size, 7, 18)` where sequence length is 7 days.
- **Layer 1 (InputLayer):** `shape=(None, 7, 18)`
- **Layer 2 (LSTM):** 64 hidden units, `tanh` activation, `sigmoid` recurrent gate, `return_sequences=True`.
- **Layer 3 (Dropout):** Rate $0.20$ (randomly drops 20% of recurrent feature channels to prevent co-adaptation).
- **Layer 4 (LSTM):** 32 hidden units, `tanh` activation, `return_sequences=False` (encodes the temporal trajectory into a fixed 32-dimensional latent vector).
- **Layer 5 (Dropout):** Rate $0.20$.
- **Layer 6 (Dense):** 16 units, `relu` activation (non-linear feature projection).
- **Layer 7 (Dense Output):** 1 unit, `linear` activation (outputs scalar normalized predicted $\text{PM}_{2.5}$).
- **Optimization:** Adam optimizer ($\text{lr} = 0.001$), loss function: Mean Squared Error (`mse`).

---

## 6. Empirical Performance Benchmark

Evaluated across **9,202 test records** under identical conditions ([`models/fair_model_comparison.json`](file:///c:/Users/naray/OneDrive/Desktop/Urban_Air_Quality_Project_Backup/air_quality_project/models/fair_model_comparison.json)):

| Evaluation Metric | Baseline Persistence ($T$) | Random Forest Regressor | Stacked LSTM Network | Winner / Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **MAE** ($\mu g/m^3$) | 11.15 | **12.06** | 12.20 | **Random Forest** has lower typical deviation across standard days. |
| **RMSE** ($\mu g/m^3$) | 21.21 | 19.96 | **19.64** | **LSTM** penalizes large outliers better and handles non-linear spikes. |
| **$R^2$ Score** | 74.60% | 77.55% | **78.26%** | **LSTM** explains a higher proportion of overall variance ($+0.71\%$). |

### Why Does Random Forest Have a Lower MAE while LSTM Has a Lower RMSE and Higher $R^2$?
- **MAE (Mean Absolute Error):** Treats all errors linearly ($|y - \hat{y}|$). Random Forest generates predictions that are slightly closer to the median for moderate, average-pollution days, giving it a slightly lower linear error.
- **RMSE (Root Mean Squared Error):** Squares the errors ($(y - \hat{y})^2$) before averaging. This heavily penalizes large forecast mistakes during extreme pollution episodes or sudden atmospheric shifts.
- Because LSTM models the sequential dynamics of the preceding 7 days, it anticipates multi-day accumulation patterns better than a static single-day tree, making fewer severe forecasting errors during rapid pollution surges. This results in a superior **RMSE** and **$R^2$ score**.
