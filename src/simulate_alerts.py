import pandas as pd
from tourist_model import load_model, predict_anomalies

WALK_MODEL_PATH = "models/isolation_forest.pkl"
WALK_SCALER_PATH = "models/scaler.pkl"


def advanced_safety_monitor(df):
    print("\n" + "=" * 55)
    print(" 🛡️ SMART TOURIST MONITORING ACTIVE 🛡️")
    print("=" * 55)

    df["smoothed_speed"] = df["speed_mps"].rolling(window=2, min_periods=1).mean()

    for _, row in df.iterrows():
        current_speed = row["speed_mps"]
        smoothed_speed = row["smoothed_speed"]
        is_base_anomaly = row["is_anomaly"]
        speed_kmh = current_speed * 3.6

        current_mode = "DRIVING 🚕" if smoothed_speed > 7.0 else "WALKING 🚶"

        alert_triggered = False
        alert_reason = ""

        if current_mode == "WALKING 🚶":
            if is_base_anomaly and current_speed > 10.0:
                alert_triggered = True
                alert_reason = "Abnormal movement! Possible forced vehicle entry."

        elif current_mode == "DRIVING 🚕":
            if current_speed < 1.0 and row["acceleration"] < -15.0:
                alert_triggered = True
                alert_reason = "CRASH DETECTED! Sudden deceleration."
            elif speed_kmh > 140.0:
                alert_triggered = True
                alert_reason = f"DANGER: Extreme speed ({speed_kmh:.1f} km/h)."

        time_str = row["datetime"].strftime("%H:%M:%S")
        print(f"[{time_str}] Mode: {current_mode} | Speed: {speed_kmh:>6.1f} km/h", end=" ")

        if alert_triggered:
            print(f"| ❌ ALERT: {alert_reason}")
        else:
            print("| ✅ Safe")


def main():
    print("🧠 Loading walking model...")
    walking_model, walking_scaler = load_model(
        model_path=WALK_MODEL_PATH,
        scaler_path=WALK_SCALER_PATH
    )

    new_trip_data = pd.DataFrame({
        "latitude": [39.984702, 39.984683, 39.984686, 40.000000, 40.020000, 40.020000],
        "longitude": [116.318417, 116.318450, 116.318417, 116.350000, 116.400000, 116.400000],
        "datetime": pd.to_datetime([
            "2026-03-26 10:00:00",
            "2026-03-26 10:00:05",
            "2026-03-26 10:00:10",
            "2026-03-26 10:00:15",
            "2026-03-26 10:00:20",
            "2026-03-26 10:00:25"
        ]),
        "source_file": ["live_stream"] * 6
    })

    print("🔍 Processing telemetry...")
    predictions = predict_anomalies(
        new_data=new_trip_data,
        model=walking_model,
        scaler=walking_scaler
    )

    advanced_safety_monitor(predictions)


if __name__ == "__main__":
    main()