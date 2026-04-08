import ast
import joblib
import pandas as pd
from tourist_model import engineer_features

MODEL_PATH = "models/driving_model.pkl"
SCALER_PATH = "models/driving_scaler.pkl"
TEST_CSV = "porto_data/test.csv"


def validate_model():
    print("🧪 Loading driving model and test dataset...")

    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        test_df_raw = pd.read_csv(TEST_CSV, nrows=1000)
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    records = []
    for _, row in test_df_raw.iterrows():
        polyline = ast.literal_eval(row["POLYLINE"])
        if not polyline:
            continue

        for i, coords in enumerate(polyline):
            records.append({
                "source_file": str(row["TRIP_ID"]),
                "longitude": coords[0],
                "latitude": coords[1],
                "datetime": pd.to_datetime(row["TIMESTAMP"] + (i * 15), unit="s")
            })

    test_data = pd.DataFrame(records)
    print(f"✅ Extracted {len(test_data)} points from test.csv")

    processed_test = engineer_features(test_data, stop_speed_threshold=1.0)
    feature_cols = ["speed_mps", "acceleration", "stop_duration_s"]

    X_test = scaler.transform(processed_test[feature_cols].fillna(0))
    predictions = model.predict(X_test)
    scores = model.decision_function(X_test)

    processed_test["is_anomaly"] = [p == -1 for p in predictions]
    processed_test["anomaly_score"] = scores

    total = len(processed_test)
    anomalies = int(processed_test["is_anomaly"].sum())
    normal_pct = ((total - anomalies) / total) * 100 if total else 0

    print("\n" + "=" * 40)
    print("📊 REAL-WORLD TEST RESULTS")
    print("=" * 40)
    print(f"Total Points Tested: {total}")
    print(f"Normal Points:       {total - anomalies} ({normal_pct:.2f}%)")
    print(f"Anomalies Flagged:   {anomalies} ({100 - normal_pct:.2f}%)")
    print("=" * 40)

    if total > 0:
        most_anomalous = processed_test.nsmallest(1, "anomaly_score")
        print("\n🚩 Most Anomalous Point Found:")
        print(f"Trip ID: {most_anomalous['source_file'].values[0]}")
        print(f"Speed:   {most_anomalous['speed_mps'].values[0] * 3.6:.1f} km/h")
        print(f"Accel:   {most_anomalous['acceleration'].values[0]:.2f} m/s²")


if __name__ == "__main__":
    validate_model()