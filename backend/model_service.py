"""
Model Service: Coordinates loading and executing Random Forest and LSTM models,
handling feature transformation, lookback sequence generation, and CPCB AQI scoring.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import keras

from backend.cpcb_aqi import calculate_pm25_subindex
from backend.data_service import DataService

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


class ModelService:
    def __init__(self, data_service: DataService):
        self.data_service = data_service
        self.rf_model = None
        self.lstm_model = None
        self.features_list: List[str] = []
        self.lstm_features: List[str] = []
        self.sequence_length: int = 7
        self.feature_scaler = None
        self.target_scaler = None
        self.le_city = None
        self.le_season = None
        self.le_bucket = None
        self.evaluation_metrics = {}
        self.fair_comparison = {}
        self._load_artifacts()

    def _load_artifacts(self):
        print("[ModelService] Loading model artifacts...")
        # 1. Feature lists & sequence length
        feat_path = os.path.join(MODELS_DIR, "features_list.pkl")
        self.features_list = joblib.load(feat_path)
        self.lstm_features = joblib.load(os.path.join(MODELS_DIR, "lstm_features.pkl"))
        self.sequence_length = int(joblib.load(os.path.join(MODELS_DIR, "lstm_sequence_length.pkl")))

        # 2. Scalers & Encoders
        self.feature_scaler = joblib.load(os.path.join(MODELS_DIR, "lstm_feature_scaler.pkl"))
        self.target_scaler = joblib.load(os.path.join(MODELS_DIR, "lstm_target_scaler.pkl"))
        self.le_city = joblib.load(os.path.join(PROJECT_ROOT, "le_city.pkl"))
        self.le_season = joblib.load(os.path.join(PROJECT_ROOT, "le_season.pkl"))
        self.le_bucket = joblib.load(os.path.join(PROJECT_ROOT, "le_bucket.pkl"))

        # 3. Random Forest Model
        rf_path = os.path.join(MODELS_DIR, "random_forest_pm25.pkl")
        self.rf_model = joblib.load(rf_path)
        print(f"[ModelService] Random Forest loaded ({len(self.rf_model.estimators_)} trees).")

        # 4. LSTM Neural Network
        lstm_path = os.path.join(MODELS_DIR, "lstm_pm25.keras")
        self.lstm_model = keras.models.load_model(lstm_path)
        print(f"[ModelService] LSTM loaded. Input shape: {self.lstm_model.input_shape}")

        # 5. Benchmark Metrics
        with open(os.path.join(MODELS_DIR, "evaluation_metrics.json"), "r") as f:
            self.evaluation_metrics = json.load(f)
        with open(os.path.join(MODELS_DIR, "fair_model_comparison.json"), "r") as f:
            self.fair_comparison = json.load(f)

        print("[ModelService] All artifacts and models successfully initialized.")

    def get_feature_importances(self) -> List[Dict[str, Any]]:
        """Returns feature importances from Random Forest sorted descending."""
        importances = self.rf_model.feature_importances_
        items = []
        for name, imp in zip(self.features_list, importances):
            items.append({
                "feature": name,
                "importance": float(round(imp * 100, 2)),
                "raw_importance": float(imp)
            })
        items.sort(key=lambda x: x["raw_importance"], reverse=True)
        return items

    def get_benchmark_metrics(self) -> Dict[str, Any]:
        """Returns saved comparative metrics."""
        return {
            "evaluation_metrics": self.evaluation_metrics,
            "fair_comparison": self.fair_comparison
        }

    def predict_next_day_city(
        self,
        city: str,
        reference_date: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Runs dual-model next-day prediction (Random Forest & LSTM) for a given city
        using the actual historical lookback window.
        """
        # Retrieve 7-day lookback sequence
        seq_df = self.data_service.get_recent_sequence(
            city=city,
            target_date=reference_date,
            sequence_length=self.sequence_length
        )
        
        last_row = seq_df.iloc[-1]
        actual_ref_date = str(last_row['DATE'])
        ref_dt = datetime.strptime(actual_ref_date, "%Y-%m-%d")
        next_dt = ref_dt + timedelta(days=1)
        next_date_str = next_dt.strftime("%Y-%m-%d")

        # Extract 18 features for Random Forest (day T)
        rf_features = seq_df.iloc[[-1]][self.features_list].copy()
        rf_pm25_pred = float(self.rf_model.predict(rf_features)[0])
        rf_pm25_pred = max(0.0, round(rf_pm25_pred, 2))

        # Extract and scale 7x18 matrix for LSTM
        lstm_matrix = seq_df[self.lstm_features].values.astype(np.float32)
        scaled_matrix = self.feature_scaler.transform(lstm_matrix)
        lstm_input = np.expand_dims(scaled_matrix, axis=0) # shape (1, 7, 18)
        
        lstm_scaled_pred = self.lstm_model.predict(lstm_input, verbose=0)
        lstm_unscaled_pred = float(self.target_scaler.inverse_transform(lstm_scaled_pred)[0][0])
        lstm_pm25_pred = max(0.0, round(lstm_unscaled_pred, 2))

        # Calculate CPCB sub-index & category for both models
        rf_aqi, rf_bucket, rf_color, rf_adv = calculate_pm25_subindex(rf_pm25_pred)
        lstm_aqi, lstm_bucket, lstm_color, lstm_adv = calculate_pm25_subindex(lstm_pm25_pred)

        # Current (Day T) context
        current_pm25 = float(round(last_row['PM2.5'], 2))
        current_aqi = int(last_row['AQI'])
        current_bucket = str(last_row['AQI_Bucket'])

        # Contextual 7-day readings for transparency
        history_context = []
        for _, r in seq_df.iterrows():
            history_context.append({
                "date": str(r['DATE']),
                "pm25": float(round(r['PM2.5'], 2)),
                "aqi": int(r['AQI']),
                "bucket": str(r['AQI_Bucket'])
            })

        # Consensus delta
        rf_delta = round(rf_pm25_pred - current_pm25, 2)
        lstm_delta = round(lstm_pm25_pred - current_pm25, 2)

        return {
            "city": city,
            "reference_date": actual_ref_date,
            "forecast_date": next_date_str,
            "current_observation": {
                "date": actual_ref_date,
                "pm25": current_pm25,
                "aqi": current_aqi,
                "bucket": current_bucket
            },
            "random_forest": {
                "predicted_pm25": rf_pm25_pred,
                "predicted_aqi": rf_aqi,
                "category": rf_bucket,
                "color": rf_color,
                "health_advisory": rf_adv,
                "delta_from_today": rf_delta
            },
            "lstm": {
                "predicted_pm25": lstm_pm25_pred,
                "predicted_aqi": lstm_aqi,
                "category": lstm_bucket,
                "color": lstm_color,
                "health_advisory": lstm_adv,
                "delta_from_today": lstm_delta
            },
            "ensemble_average_pm25": round((rf_pm25_pred + lstm_pm25_pred) / 2.0, 2),
            "lookback_history": history_context
        }

    def predict_custom_scenario(self, input_features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs prediction for user-supplied custom parameters (what-if scenarios).
        Requires values for the 18 model features.
        """
        # Validate that all 18 features exist
        missing = [f for f in self.features_list if f not in input_features]
        if missing:
            raise ValueError(f"Missing required scenario features: {missing}")

        row = [float(input_features[f]) for f in self.features_list]
        df_row = pd.DataFrame([row], columns=self.features_list)

        # RF prediction
        rf_pred = float(self.rf_model.predict(df_row)[0])
        rf_pred = max(0.0, round(rf_pred, 2))
        rf_aqi, rf_bucket, rf_color, rf_adv = calculate_pm25_subindex(rf_pred)

        # For LSTM custom scenario, repeat 7 days or use provided sequence
        if "sequence_matrix" in input_features and len(input_features["sequence_matrix"]) == 7:
            matrix = np.array(input_features["sequence_matrix"], dtype=np.float32)
        else:
            # Baseline replicate row across 7 timesteps
            matrix = np.repeat(np.array([row], dtype=np.float32), 7, axis=0)

        scaled_matrix = self.feature_scaler.transform(matrix)
        lstm_input = np.expand_dims(scaled_matrix, axis=0)
        lstm_scaled = self.lstm_model.predict(lstm_input, verbose=0)
        lstm_unscaled = float(self.target_scaler.inverse_transform(lstm_scaled)[0][0])
        lstm_pred = max(0.0, round(lstm_unscaled, 2))
        lstm_aqi, lstm_bucket, lstm_color, lstm_adv = calculate_pm25_subindex(lstm_pred)

        return {
            "scenario_inputs": input_features,
            "random_forest": {
                "predicted_pm25": rf_pred,
                "predicted_aqi": rf_aqi,
                "category": rf_bucket,
                "color": rf_color,
                "health_advisory": rf_adv
            },
            "lstm": {
                "predicted_pm25": lstm_pred,
                "predicted_aqi": lstm_aqi,
                "category": lstm_bucket,
                "color": lstm_color,
                "health_advisory": lstm_adv
            },
            "ensemble_pm25": round((rf_pred + lstm_pred) / 2.0, 2)
        }

    def get_multi_city_forecasts(self) -> List[Dict[str, Any]]:
        """
        Runs next-day predictions across all 26 cities using their latest recorded data.
        """
        results = []
        for city in self.data_service.cities:
            try:
                pred = self.predict_next_day_city(city=city)
                results.append({
                    "city": city,
                    "reference_date": pred["reference_date"],
                    "forecast_date": pred["forecast_date"],
                    "current_pm25": pred["current_observation"]["pm25"],
                    "current_aqi": pred["current_observation"]["aqi"],
                    "current_bucket": pred["current_observation"]["bucket"],
                    "rf_pm25": pred["random_forest"]["predicted_pm25"],
                    "rf_aqi": pred["random_forest"]["predicted_aqi"],
                    "rf_category": pred["random_forest"]["category"],
                    "rf_color": pred["random_forest"]["color"],
                    "lstm_pm25": pred["lstm"]["predicted_pm25"],
                    "lstm_aqi": pred["lstm"]["predicted_aqi"],
                    "lstm_category": pred["lstm"]["category"],
                    "lstm_color": pred["lstm"]["color"],
                    "ensemble_pm25": pred["ensemble_average_pm25"]
                })
            except Exception as e:
                print(f"[ModelService] Forecast error for {city}: {e}")
        return results
