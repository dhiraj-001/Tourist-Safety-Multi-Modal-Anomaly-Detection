import os
import glob
import logging
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURE_COLS = ["speed_mps", "acceleration", "stop_duration_s"]


# =============================================================================
# DATA LOADING
# =============================================================================
def load_plt_file(filepath: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(
            filepath,
            skiprows=6,
            header=None,
            names=["latitude", "longitude", "zero", "altitude", "days", "date", "time"],
            dtype={"date": str, "time": str},
        )

        if df.empty:
            logger.warning("Empty file skipped: %s", filepath)
            return None

        df = df[["latitude", "longitude", "date", "time"]].copy()
        df["source_file"] = os.path.basename(filepath)
        return df

    except Exception as exc:
        logger.error("Failed to read %s — %s", filepath, exc)
        return None


def load_all_trajectories(data_folder: str, file_ext: str = "plt") -> pd.DataFrame:
    pattern = os.path.join(data_folder, "**", f"*.{file_ext}")
    files = glob.glob(pattern, recursive=True)

    if not files:
        raise FileNotFoundError(
            f"No .{file_ext} files found under '{data_folder}'. Check the folder path."
        )

    logger.info("Found %d trajectory file(s) in '%s'.", len(files), data_folder)

    frames = []
    for fp in files:
        df = load_plt_file(fp)
        if df is not None:
            frames.append(df)

    if not frames:
        raise ValueError("All trajectory files were empty or unreadable.")

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Total raw rows loaded: %d", len(combined))

    combined["datetime"] = pd.to_datetime(
        combined["date"] + " " + combined["time"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )

    combined.sort_values(["source_file", "datetime"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    logger.info("Data loaded and sorted. Shape: %s", combined.shape)
    return combined


# =============================================================================
# PREPROCESSING
# =============================================================================
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    original_len = len(df)
    df = df.copy()

    df.dropna(subset=["datetime", "latitude", "longitude"], inplace=True)

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df.dropna(subset=["latitude", "longitude"], inplace=True)

    valid_coords = (
        df["latitude"].between(-90, 90) &
        df["longitude"].between(-180, 180)
    )
    df = df[valid_coords]

    df.drop_duplicates(subset=["source_file", "datetime"], inplace=True)

    dropped = original_len - len(df)
    logger.info(
        "Preprocessing complete. Dropped %d invalid rows. Remaining: %d",
        dropped, len(df)
    )
    return df.reset_index(drop=True)


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================
def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))

    r = 6371000.0
    return c * r


def engineer_features(df: pd.DataFrame, stop_speed_threshold: float = 0.5) -> pd.DataFrame:
    df = df.copy()

    df["prev_lat"] = df.groupby("source_file")["latitude"].shift()
    df["prev_lon"] = df.groupby("source_file")["longitude"].shift()
    df["prev_time"] = df.groupby("source_file")["datetime"].shift()

    df["distance_m"] = haversine_distance(
        df["prev_lat"], df["prev_lon"],
        df["latitude"], df["longitude"]
    )

    df["time_diff_s"] = (df["datetime"] - df["prev_time"]).dt.total_seconds()

    df["speed_mps"] = df["distance_m"] / df["time_diff_s"]
    df["speed_mps"] = df["speed_mps"].replace([np.inf, -np.inf], np.nan).fillna(0)

    df["acceleration"] = df.groupby("source_file")["speed_mps"].diff().fillna(0)

    df["is_stop"] = df["speed_mps"] < stop_speed_threshold
    df["stop_group"] = (df["is_stop"] != df.groupby("source_file")["is_stop"].shift()).cumsum()
    df["stop_duration_s"] = df.groupby(["source_file", "stop_group"])["time_diff_s"].cumsum().fillna(0)

    df["speed_mps"] = df["speed_mps"].clip(lower=0, upper=83.0)
    df["acceleration"] = df["acceleration"].replace([np.inf, -np.inf], np.nan).fillna(0)

    df.drop(columns=["prev_lat", "prev_lon", "prev_time", "stop_group"], inplace=True)

    logger.info("Feature engineering complete.")
    return df


# =============================================================================
# MODEL BUILDING
# =============================================================================
def build_model(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    contamination: float = 0.02,
    random_state: int = 42
):
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found in DataFrame: {missing}")

    X = df[feature_cols].copy().fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    logger.info(
        "IsolationForest trained on %d samples | contamination=%.3f",
        len(X_scaled), contamination
    )
    return model, scaler, X_scaled


# =============================================================================
# DETECTION
# =============================================================================
def detect_anomalies(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
    feature_cols: list[str] = FEATURE_COLS
) -> pd.DataFrame:
    df = df.copy()

    X = df[feature_cols].copy().fillna(0.0)
    X_scaled = scaler.transform(X)

    df["anomaly"] = model.predict(X_scaled)
    df["anomaly_score"] = model.decision_function(X_scaled)
    df["is_anomaly"] = df["anomaly"] == -1

    n_anomalies = int(df["is_anomaly"].sum())
    pct = n_anomalies / len(df) * 100 if len(df) else 0

    logger.info(
        "Anomalies detected: %d / %d rows (%.2f%%)",
        n_anomalies, len(df), pct
    )

    return df


# =============================================================================
# VISUALIZATION
# =============================================================================
def plot_trajectories(
    df: pd.DataFrame,
    max_points: int = 100_000,
    save_path: str | None = "outputs/anomaly_map.png"
) -> None:
    if "is_anomaly" not in df.columns:
        raise RuntimeError("Run detect_anomalies() before plotting.")

    plot_df = df.copy()
    if len(df) > max_points:
        normal = df[~df["is_anomaly"]].sample(
            min(int(max_points * 0.98), len(df[~df["is_anomaly"]])),
            random_state=42
        )
        anomalous = df[df["is_anomaly"]].sample(
            min(int(max_points * 0.02) + 1, len(df[df["is_anomaly"]])),
            random_state=42
        )
        plot_df = pd.concat([normal, anomalous])

    normal_pts = plot_df[~plot_df["is_anomaly"]]
    anomalous_pts = plot_df[plot_df["is_anomaly"]]

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    ax.scatter(
        normal_pts["longitude"], normal_pts["latitude"],
        s=2, c="#3a9bd5", alpha=0.4, label="Normal", linewidths=0,
    )

    ax.scatter(
        anomalous_pts["longitude"], anomalous_pts["latitude"],
        s=40, c="#ff4c4c", alpha=0.85, label="Anomaly",
        edgecolors="#ff9999", linewidths=0.5, zorder=5,
    )

    ax.set_xlabel("Longitude", color="#cccccc")
    ax.set_ylabel("Latitude", color="#cccccc")
    ax.set_title("GPS Trajectory Anomaly Detection", color="#ffffff", fontsize=14)
    ax.tick_params(colors="#aaaaaa")

    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    legend_handles = [
        mpatches.Patch(color="#3a9bd5", label=f"Normal ({len(normal_pts):,})"),
        mpatches.Patch(color="#ff4c4c", label=f"Anomaly ({len(anomalous_pts):,})"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        facecolor="#1c1f26",
        edgecolor="#444444",
        labelcolor="#eeeeee",
    )

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    plt.show()


def plot_feature_distributions(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    save_path: str | None = "outputs/feature_distributions.png"
) -> None:
    normal = df[~df["is_anomaly"]]
    anomalous = df[df["is_anomaly"]]

    fig, axes = plt.subplots(1, len(feature_cols), figsize=(5 * len(feature_cols), 4))
    fig.patch.set_facecolor("#0d1117")

    if len(feature_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, feature_cols):
        ax.set_facecolor("#0d1117")
        ax.hist(
            normal[col].clip(upper=normal[col].quantile(0.99)),
            bins=60, alpha=0.6, density=True, label="Normal", color="#3a9bd5"
        )
        ax.hist(
            anomalous[col].clip(upper=anomalous[col].quantile(0.99)),
            bins=60, alpha=0.7, density=True, label="Anomaly", color="#ff4c4c"
        )
        ax.set_title(col, color="#ffffff")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.legend(facecolor="#1c1f26", edgecolor="#444444", labelcolor="#eeeeee")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    plt.show()


# =============================================================================
# SAVE / LOAD
# =============================================================================
def save_model(
    model: IsolationForest,
    scaler: StandardScaler,
    model_path: str,
    scaler_path: str
) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    logger.info("Model saved → %s", model_path)
    logger.info("Scaler saved → %s", scaler_path)


def load_model(model_path: str, scaler_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: '{model_path}'")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: '{scaler_path}'")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    logger.info("Model and scaler loaded successfully.")
    return model, scaler


# =============================================================================
# REUSABLE PREDICTION
# =============================================================================
def predict_anomalies(
    new_data: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
    feature_cols: list[str] = FEATURE_COLS,
    stop_speed_threshold: float = 0.5,
) -> pd.DataFrame:
    if "datetime" not in new_data.columns:
        if "date" in new_data.columns and "time" in new_data.columns:
            new_data = new_data.copy()
            new_data["datetime"] = pd.to_datetime(
                new_data["date"] + " " + new_data["time"],
                format="%Y-%m-%d %H:%M:%S",
                errors="coerce",
            )
        else:
            raise ValueError("new_data must contain 'datetime' or both 'date' and 'time'.")

    if "source_file" not in new_data.columns:
        new_data = new_data.copy()
        new_data["source_file"] = "input"

    cleaned = preprocess(new_data)
    featured = engineer_features(cleaned, stop_speed_threshold=stop_speed_threshold)
    result = detect_anomalies(featured, model, scaler, feature_cols)

    return result