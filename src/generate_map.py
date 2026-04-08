import os
import pandas as pd
import folium
from tourist_model import load_model, engineer_features

WALK_MODEL_PATH = "models/isolation_forest.pkl"
WALK_SCALER_PATH = "models/scaler.pkl"
DRIVE_MODEL_PATH = "models/driving_model.pkl"
DRIVE_SCALER_PATH = "models/driving_scaler.pkl"


def main():
    print("🧠 Loading multi-model AI engine...")
    walk_model, walk_scaler = load_model(WALK_MODEL_PATH, WALK_SCALER_PATH)
    drive_model, drive_scaler = load_model(DRIVE_MODEL_PATH, DRIVE_SCALER_PATH)

    new_trip = pd.DataFrame({
        "latitude": [26.1670, 26.1672, 26.1674, 26.1550, 26.1400, 26.1400],
        "longitude": [91.7050, 91.7052, 91.7055, 91.7400, 91.7700, 91.7700],
        "datetime": pd.to_datetime([
            "2026-03-27 10:00:00",
            "2026-03-27 10:00:05",
            "2026-03-27 10:00:10",
            "2026-03-27 10:00:15",
            "2026-03-27 10:00:20",
            "2026-03-27 10:00:25"
        ]),
        "source_file": ["live_stream"] * 6
    })

    df = engineer_features(new_trip)
    df["smoothed_speed"] = df["speed_mps"].rolling(window=2, min_periods=1).mean()

    start_lat, start_lon = df.iloc[0]["latitude"], df.iloc[0]["longitude"]
    tourist_map = folium.Map(location=[start_lat, start_lon], zoom_start=14, tiles="CartoDB dark_matter")

    print("🗺️ Generating interactive map...")
    feature_cols = ["speed_mps", "acceleration", "stop_duration_s"]
    route_coordinates = []

    for _, row in df.iterrows():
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

        coords = [row["latitude"], row["longitude"]]
        route_coordinates.append(coords)

        if is_anomaly:
            folium.CircleMarker(
                location=coords,
                radius=10,
                color="red",
                fill=True,
                fill_color="red",
                fill_opacity=0.7,
                popup=f"🚨 EMERGENCY: {mode} anomaly<br>Speed: {current_speed * 3.6:.1f} km/h"
            ).add_to(tourist_map)
        else:
            folium.CircleMarker(
                location=coords,
                radius=5,
                color="#3a9bd5",
                fill=True,
                fill_color="#3a9bd5",
                fill_opacity=0.7,
                popup=f"✅ Safe ({mode})<br>Speed: {current_speed * 3.6:.1f} km/h"
            ).add_to(tourist_map)

    folium.PolyLine(route_coordinates, color="#3a9bd5", weight=2.5, opacity=0.8).add_to(tourist_map)

    os.makedirs("outputs", exist_ok=True)
    map_filename = "outputs/tourist_live_map.html"
    tourist_map.save(map_filename)
    print(f"✅ Map saved successfully as {map_filename}")


if __name__ == "__main__":
    main()