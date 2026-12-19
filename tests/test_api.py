"""
API Test Suite: Verifies all FastAPI endpoints, model predictions,
and error handling.
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"]["random_forest"] is True
    assert data["models_loaded"]["lstm"] is True
    assert data["total_cities"] == 26
    assert data["dataset_records"] == 29349


def test_cities_endpoint():
    response = client.get("/api/cities")
    assert response.status_code == 200
    data = response.json()
    assert "cities" in data
    cities = data["cities"]
    assert len(cities) == 26
    # Verify city record format
    sample = cities[0]
    assert "city" in sample
    assert "total_records" in sample
    assert "latest_pm25" in sample
    assert "latest_aqi" in sample


def test_historical_endpoint():
    response = client.get("/api/historical?city=Ahmedabad&limit=10")
    assert response.status_code == 200
    data = response.json()
    assert data["city"] == "Ahmedabad"
    assert "records" in data
    assert len(data["records"]) == 10
    assert "stats" in data
    assert "avg_pm25" in data["stats"]
    assert "avg_aqi" in data["stats"]


def test_historical_invalid_city():
    response = client.get("/api/historical?city=InvalidCityXYZ")
    assert response.status_code == 404


def test_metrics_endpoint():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "evaluation_metrics" in data
    assert "fair_comparison" in data
    assert "random_forest" in data["fair_comparison"]
    assert "lstm" in data["fair_comparison"]


def test_feature_importance_endpoint():
    response = client.get("/api/feature-importance")
    assert response.status_code == 200
    data = response.json()
    assert "features" in data
    features = data["features"]
    assert len(features) == 18
    # PM2.5 should be top feature
    assert features[0]["feature"] == "PM2.5"
    assert features[0]["importance"] > 70.0


def test_predict_next_day_endpoint():
    payload = {
        "city": "Delhi"
    }
    response = client.post("/api/predict/next-day", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["city"] == "Delhi"
    assert "random_forest" in data
    assert "lstm" in data
    assert "predicted_pm25" in data["random_forest"]
    assert "predicted_aqi" in data["random_forest"]
    assert "category" in data["random_forest"]
    assert "health_advisory" in data["random_forest"]
    assert "predicted_pm25" in data["lstm"]
    assert "ensemble_average_pm25" in data
    assert len(data["lookback_history"]) == 7


def test_multi_city_forecasts_endpoint():
    response = client.get("/api/forecasts/multi-city")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 26
    assert len(data["forecasts"]) == 26
    sample = data["forecasts"][0]
    assert "rf_pm25" in sample
    assert "lstm_pm25" in sample
    assert "rf_category" in sample


def test_export_csv_endpoint():
    response = client.get("/api/export/csv?export_type=forecast")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]
