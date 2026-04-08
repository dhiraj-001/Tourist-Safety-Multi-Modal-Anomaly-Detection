from tourist_model import (
    load_all_trajectories,
    preprocess,
    engineer_features,
    build_model,
    detect_anomalies,
    plot_trajectories,
    plot_feature_distributions,
    save_model,
)

DATA_FOLDER = "datasets"
MODEL_PATH = "models/isolation_forest.pkl"
SCALER_PATH = "models/scaler.pkl"


def main():
    print("🚶 Loading walking trajectory data...")
    raw_df = load_all_trajectories(DATA_FOLDER, file_ext="plt")

    print("🧹 Preprocessing...")
    clean_df = preprocess(raw_df)

    print("🧮 Engineering features...")
    feat_df = engineer_features(clean_df, stop_speed_threshold=0.5)

    # Remove unrealistic walking speed glitches
    feat_df = feat_df[feat_df["speed_mps"] <= 12.0].copy()

    print("🧠 Training walking anomaly model...")
    model, scaler, _ = build_model(
        feat_df,
        contamination=0.02
    )

    print("🔍 Detecting anomalies...")
    result_df = detect_anomalies(feat_df, model, scaler)

    print("📊 Saving plots...")
    plot_trajectories(result_df, save_path="outputs/anomaly_map.png")
    plot_feature_distributions(result_df, save_path="outputs/feature_distributions.png")

    print("💾 Saving model...")
    save_model(model, scaler, MODEL_PATH, SCALER_PATH)

    print("✅ Walking model training complete!")


if __name__ == "__main__":
    main()