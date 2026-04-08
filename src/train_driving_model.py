import ast
import pandas as pd

from tourist_model import engineer_features, build_model, save_model

TRAIN_CSV = "datasets/porto_data/train.csv"
MODEL_PATH = "models/driving_model.pkl"
SCALER_PATH = "models/driving_scaler.pkl"


def main():
    print("🚕 Loading Porto taxi training data...")
    df_raw = pd.read_csv(TRAIN_CSV, nrows=5000)

    print("⚙️ Filtering rows...")
    df_raw = df_raw[df_raw["MISSING_DATA"] == False]
    df_raw = df_raw[df_raw["POLYLINE"] != "[]"]

    print("🧮 Unpacking POLYLINE data...")
    records = []

    for _, row in df_raw.iterrows():
        polyline = ast.literal_eval(row["POLYLINE"])
        start_time_unix = row["TIMESTAMP"]
        trip_id = str(row["TRIP_ID"])

        for i, coords in enumerate(polyline):
            lon, lat = coords[0], coords[1]
            current_time = pd.to_datetime(start_time_unix + (i * 15), unit="s")

            records.append({
                "source_file": trip_id,
                "longitude": lon,
                "latitude": lat,
                "datetime": current_time
            })

    driving_df = pd.DataFrame(records)
    print(f"✅ Extracted {len(driving_df)} GPS points.")

    print("🧮 Engineering driving features...")
    featured_driving_df = engineer_features(driving_df, stop_speed_threshold=1.0)

    # Remove strong GPS glitches
    featured_driving_df = featured_driving_df[featured_driving_df["speed_mps"] <= 45.0].copy()

    print("🧠 Training driving anomaly model...")
    feature_cols = ["speed_mps", "acceleration", "stop_duration_s"]

    driving_model, driving_scaler, _ = build_model(
        featured_driving_df,
        feature_cols=feature_cols,
        contamination=0.01
    )

    print("💾 Saving driving model...")
    save_model(
        driving_model,
        driving_scaler,
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH
    )

    print("✅ Driving model training complete!")


if __name__ == "__main__":
    main()