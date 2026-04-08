# 🛡️ Smart Tourist Safety Anomaly Detection AI

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-brightgreen?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)

## 🚀 Overview

A real-time, multi-modal anomaly detection system for tourist safety. Analyzes GPS trajectories to detect dangerous situations:

- 🚨 Sudden abnormal movements (e.g., abduction)
- 🚗 High-speed to sudden stop (e.g., crash)
- ⚠️ Unusual behavior patterns

Uses transport mode classification (walking/driving) + context-aware Isolation Forest models.

## 🧠 Core Pipeline

1. **Transport Mode Detection**: Walking vs Driving
2. **Feature Extraction**: Speed, acceleration, stop duration
3. **Anomaly Detection**: Mode-specific models
4. **Alerts & Visualization**: Real-time API + Folium maps

## 🧱 Architecture

![System Architecture](mermaid-diagram.png)

## 📂 Project Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── mermaid-diagram.png
├── datasets/
│   ├── Data/          # 000-181: Walking trajectories (GeoLife-style)
│   └── porto_data/    # Porto Taxi driving dataset
├── models/
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   ├── driving_model.pkl
│   └── driving_scaler.pkl
├── outputs/           # Maps & logs
└── src/
    ├── app.py                 # FastAPI server
    ├── tourist_model.py       # ML pipeline
    ├── train_walking_model.py # Train walking model
    ├── train_driving_model.py # Train driving model
    ├── validate_driving_model.py
    ├── simulate_alerts.py     # Demo simulation
    └── generate_map.py        # Folium viz
```

## ⚙️ Key Features

- 🤖 Dual models: Walking & Driving Isolation Forests
- ⚡ FastAPI inference + Pydantic validation
- 📊 Real-time processing (NumPy/Pandas)
- 🗺️ Interactive anomaly maps (Folium)
- 🧪 Simulation mode for testing

## ⚡ Quick Start

1. **Setup**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   pip install -r requirements.txt
   ```

2. **Train Models** (requires datasets/)
   ```bash
   python src/train_walking_model.py
   python src/train_driving_model.py
   ```

3. **Run Server**
   ```bash
   cd src
   uvicorn app:app --reload
   ```
   Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Datasets Setup**:
1. **Porto Taxi (Driving)**: Download [here](https://www.microsoft.com/en-in/download/details.aspx?id=52367), extract to `datasets/porto_data/`
2. **Walking Trajectories**: Place in `datasets/Data/` (000-181 subdirs)

**Note**: Very large (~50GB+); ensure disk space. Retrain models after setup.


## 📡 API Usage

**POST /analyze_route**

**Request**:
```json
{
  \"tourist_id\": \"user123\",
  \"points\": [
    {
      \"latitude\": 26.1670,
      \"longitude\": 91.7050,
      \"timestamp\": \"2024-10-01 10:00:00\"
    }
  ]
}
```

**Response**:
```json
{
  \"tourist_id\": \"user123\",
  \"system_status\": \"SAFE\",
  \"total_points_analyzed\": 10,
  \"telemetry_log\": [
    {
      \"timestamp\": \"2024-10-01 10:00:00\",
      \"speed_kmh\": 3.2,
      \"transport_mode\": \"Walking\",
      \"is_anomaly\": false
    }
  ]
}
```

## 🧪 Testing

- **Simulation**: `python src/simulate_alerts.py`
- **Map Viz**: `python src/generate_map.py` → `outputs/tourist_live_map.html`

## 📊 Datasets

| Mode   | Source       | Location             |
|--------|--------------|----------------------|
| Walking | Custom Trajectories | `datasets/Data/000-181/` |
| Driving | Porto Taxi     | `datasets/porto_data/`   |

## 🛠️ Tech Stack

| Category      | Tools                          |
|---------------|--------------------------------|
| ML            | scikit-learn, joblib           |
| Backend       | FastAPI, Uvicorn, Pydantic     |
| Data          | Pandas, NumPy                  |
| Viz           | Folium, Matplotlib             |

## 🚀 Next Steps

- WebSocket streaming
- LSTM sequence models
- Alert integrations (SMS/Email)

## 🤝 Contributing

Fork → Branch → PR

## 📄 License

MIT

