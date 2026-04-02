# ⚡ Luminous Relay Health Monitor
### APOGEE Innovation Challenge '26 · BITS Pilani

Predicts **Remaining Useful Life (RUL)** of inverter relays using ML,
with a live dashboard, real-time simulation, and MQTT pipeline mock.

---

## Quick Start (3 steps)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run everything (trains model + opens browser)
```bash
python run.py
```

That's it! Browser opens at http://localhost:8501

---

## Folder Structure
```
luminous-relay-rul/
├── run.py                  ← ONE-CLICK LAUNCHER
├── requirements.txt
├── data/
│   └── generate_dataset.py ← synthetic data generator
├── model/
│   └── train_model.py      ← trains Random Forest models
├── app/
│   └── dashboard.py        ← Streamlit web dashboard
└── mqtt_sim/
    └── mock_publisher.py   ← simulates MQTT dongle stream
```

## Features
- **RUL Estimator** – predicts remaining switching cycles
- **Alert Classifier** – Healthy / Watch / Warning / Critical
- **Radar chart** – stress factor visualization
- **Live simulation** – mock real-time MQTT data stream
- **Analytics** – dataset distribution, scatter plots
- **MODBUS map** – shows registers used from Luminous spec
