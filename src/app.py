from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd

from tourist_model import load_model, engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

WALK_MODEL_PATH = str(MODELS_DIR / "isolation_forest.pkl")
WALK_SCALER_PATH = str(MODELS_DIR / "scaler.pkl")
DRIVE_MODEL_PATH = str(MODELS_DIR / "driving_model.pkl")
DRIVE_SCALER_PATH = str(MODELS_DIR / "driving_scaler.pkl")


class GPSPoint(BaseModel):
    latitude: float
    longitude: float
    timestamp: str


class TripPayload(BaseModel):
    tourist_id: str
    points: List[GPSPoint]


app = FastAPI(
    title="Smart Tourist Safety AI",
    description="Real-time multi-model anomaly detection API",
    version="1.0.0"
)

print("🧠 Loading AI models...")
walk_model, walk_scaler = load_model(WALK_MODEL_PATH, WALK_SCALER_PATH)
drive_model, drive_scaler = load_model(DRIVE_MODEL_PATH, DRIVE_SCALER_PATH)
print("✅ Models loaded successfully.")


@app.get("/")
async def root():
    return {"message": "Welcome to Smart Tourist Safety AI. Visit /docs to test the API."}


@app.post("/analyze_route")
async def analyze_route(payload: TripPayload):
    if len(payload.points) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 GPS points.")

    data = []
    for pt in payload.points:
        data.append({
            "source_file": payload.tourist_id,
            "latitude": pt.latitude,
            "longitude": pt.longitude,
            "datetime": pd.to_datetime(pt.timestamp)
        })

    df = pd.DataFrame(data)

    try:
        df = engineer_features(df)
        df["smoothed_speed"] = df["speed_mps"].rolling(window=2, min_periods=1).mean()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data processing error: {str(e)}")

    feature_cols = ["speed_mps", "acceleration", "stop_duration_s"]
    results = []
    emergency_triggered = False

    for index, row in df.iterrows():
        if index == 0:
            continue

        row_features = pd.DataFrame([row])[feature_cols].fillna(0.0)
        current_speed = row["speed_mps"]

        if row["smoothed_speed"] > 4.0:
            mode = "Driving"
            active_model, active_scaler = drive_model, drive_scaler
        else:
            mode = "Walking"
            active_model, active_scaler = walk_model, walk_scaler

        scaled_data = active_scaler.transform(row_features)
        is_anomaly = active_model.predict(scaled_data)[0] == -1
        anomaly_score = float(active_model.decision_function(scaled_data)[0])

        alert_reason = None

        if mode == "Walking":
            if is_anomaly and current_speed > 2.5:
                emergency_triggered = True
                alert_reason = "Impossible walking speed / possible forced vehicle entry"
        else:
            speed_kmh = current_speed * 3.6
            if current_speed < 1.0 and row["acceleration"] < -15.0:
                emergency_triggered = True
                alert_reason = "Possible crash detected due to sudden deceleration"
            elif speed_kmh > 140.0:
                emergency_triggered = True
                alert_reason = "Extreme speed detected"
            elif is_anomaly:
                emergency_triggered = True
                alert_reason = "Driving anomaly detected"

        results.append({
            "timestamp": str(row["datetime"]),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "speed_kmh": round(current_speed * 3.6, 2),
            "acceleration": round(float(row["acceleration"]), 3),
            "stop_duration_s": round(float(row["stop_duration_s"]), 2),
            "transport_mode": mode,
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(anomaly_score, 6),
            "alert_reason": alert_reason
        })

    return {
        "tourist_id": payload.tourist_id,
        "system_status": "DANGER" if emergency_triggered else "SAFE",
        "total_points_analyzed": len(results),
        "telemetry_log": results
    }