"""
FastAPI Application Entrypoint: Exposes REST API endpoints for air quality analysis,
forecasting, model evaluation, and static dashboard serving.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
import io
import csv
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.data_service import DataService
from backend.model_service import ModelService

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")

app = FastAPI(
    title="Urban Air Quality Pattern and Risk Analyzer API",
    description="Predictive API using Random Forest and LSTM architectures for urban PM2.5 and AQI risk analysis.",
    version="1.0.0"
)

# Enable CORS for local development and integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Core Services
print("[Server] Initializing Data and Model Services...")
data_service = DataService()
model_service = ModelService(data_service=data_service)
print("[Server] Services successfully initialized.")


# --- Request Models ---
class PredictionRequest(BaseModel):
    city: str = Field(..., description="Target city from the 26 supported Indian urban centers")
    reference_date: Optional[str] = Field(None, description="Reference baseline date in YYYY-MM-DD format (within 2015-01-08 to 2020-07-01)")
    custom_scenario: Optional[Dict[str, float]] = Field(None, description="Optional what-if feature values override")


# --- API Endpoints ---

@app.get("/api/health")
def health_check():
    """Health status and service telemetry."""
    return {
        "status": "healthy",
        "models_loaded": {
            "random_forest": model_service.rf_model is not None,
            "lstm": model_service.lstm_model is not None
        },
        "dataset_records": len(data_service.dataframe),
        "total_cities": len(data_service.cities),
        "historical_data_range": f"{data_service.dataframe['DATE'].min()} to {data_service.dataframe['DATE'].max()}",
        "disclaimer": "All baseline observations reflect historical air quality records up to July 2020. Forecasts simulate next-day air quality trajectories based on verified machine learning and deep learning models."
    }


@app.get("/api/cities")
def get_cities():
    """Returns overview metadata and latest readings for all 26 cities."""
    try:
        return {
            "cities": data_service.get_cities_summary()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/historical")
def get_historical_data(
    city: str = Query(..., description="City name"),
    start_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    limit: int = Query(1000, description="Max daily records to return for chart performance")
):
    """Returns historical daily records and summary statistics for a city."""
    try:
        data = data_service.get_city_history(
            city=city,
            start_date=start_date,
            end_date=end_date,
            limit=limit
        )
        return data
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/forecasts/multi-city")
def get_multi_city_forecasts():
    """Generates next-day predictions across all 26 cities comparing Random Forest and LSTM."""
    try:
        forecasts = model_service.get_multi_city_forecasts()
        return {
            "count": len(forecasts),
            "forecasts": forecasts
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/metrics")
def get_model_metrics():
    """Returns evaluation metrics and fair benchmark comparisons between Random Forest and LSTM."""
    try:
        return model_service.get_benchmark_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/feature-importance")
def get_feature_importance():
    """Returns Random Forest feature importances ranked descending."""
    try:
        return {
            "features": model_service.get_feature_importances()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/next-day")
def predict_next_day(request: PredictionRequest):
    """
    Executes next-day PM2.5 prediction and CPCB AQI classification using both
    Random Forest and LSTM models.
    """
    try:
        if request.custom_scenario:
            result = model_service.predict_custom_scenario(request.custom_scenario)
            result["city"] = request.city
            result["mode"] = "custom_scenario"
            return result
        else:
            result = model_service.predict_next_day_city(
                city=request.city,
                reference_date=request.reference_date
            )
            result["mode"] = "historical_lookback"
            return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/api/export/csv")
def export_csv(
    export_type: str = Query("historical", description="'historical' or 'forecast'"),
    city: Optional[str] = Query(None, description="City for historical export"),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    """Exports historical data or multi-city forecast comparisons as a CSV download."""
    output = io.StringIO()
    writer = csv.writer(output)

    if export_type == "historical":
        if not city:
            raise HTTPException(status_code=400, detail="City parameter is required for historical export.")
        history = data_service.get_city_history(city=city, start_date=start_date, end_date=end_date, limit=10000)
        records = history["records"]
        if not records:
            raise HTTPException(status_code=404, detail="No records found to export.")

        headers = list(records[0].keys())
        writer.writerow(headers)
        for r in records:
            writer.writerow([r[h] for h in headers])
        filename = f"{city}_air_quality_historical.csv"

    elif export_type == "forecast":
        forecasts = model_service.get_multi_city_forecasts()
        if not forecasts:
            raise HTTPException(status_code=404, detail="No forecast records generated.")
        headers = list(forecasts[0].keys())
        writer.writerow(headers)
        for f in forecasts:
            writer.writerow([f[h] for h in headers])
        filename = "multi_city_next_day_forecasts.csv"
    else:
        raise HTTPException(status_code=400, detail="Invalid export_type. Choose 'historical' or 'forecast'.")

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# --- Serve Static Frontend ---
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_index():
        index_file = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"message": "Frontend index.html not yet built."}
