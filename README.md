# ⚡ Luminous Relay Health Monitor
### Predictive Maintenance System for Inverter Relays
> **APOGEE Innovation Challenge '26 · BITS Pilani**  
> Problem Statement by **Luminous Power Technologies**

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green?style=flat-square)
![Protocol](https://img.shields.io/badge/Protocol-MODBUS%20%2B%20MQTT-orange?style=flat-square)

---

## 🧠 Problem Statement

Relays inside inverters/UPS systems don't have a fixed expiry date — their
life depends on the number of switching cycles and operating conditions.
A typical inverter houses 2–20 relays, and their failure leads to complete
inverter breakdown causing unplanned downtime.

**Luminous Power Technologies** challenged us to build an intelligent
early-warning system that can:
- Estimate the **Remaining Useful Life (RUL)** of relays
- Predict failure **before it actually happens**
- Send **alerts to users and service engineers**
- Work at both **edge (inverter) level** and **cloud/server level**

---

## 💡 Our Solution

A full-stack **Predictive Maintenance Web App** using Machine Learning,
built on real MODBUS inverter parameters from the Luminous specification.

### How it works

```
Inverter Sensors → MODBUS RTU → Dongle/Gateway → MQTT Broker
                                                       ↓
                                              ML Model (Cloud)
                                                       ↓
                                         Web Dashboard + Alerts
```

The ML model takes 12 real sensor parameters (temperature, load,
switching cycles, current spikes, humidity, etc.) and outputs:

- **Remaining switching cycles** before failure
- **Estimated days** until failure
- **Health percentage** (0–100%)
- **Alert level**: Healthy / Watch / Warning / Critical

---

## 🗂️ Project Structure

```
luminous-relay-rul/
├── run.py                    ← One-click launcher (trains + opens browser)
├── requirements.txt
├── data/
│   └── generate_dataset.py   ← Synthetic dataset generator (500–1000 rows)
├── model/
│   └── train_model.py        ← Random Forest Regressor + Classifier
├── app/
│   └── dashboard.py          ← Full Streamlit web dashboard
└── mqtt_sim/
    └── mock_publisher.py     ← Simulates MQTT dongle data stream
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/luminous-relay-rul.git
cd luminous-relay-rul
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run (trains model + opens browser automatically)
```bash
python run.py
```

Open your browser at: **http://localhost:8501**

---

## 📊 Dashboard Features

| Tab | What it does |
|-----|-------------|
| **Dashboard** | Real-time RUL prediction with sliders for all 12 sensor inputs |
| **Live Simulation** | Simulates MQTT data stream from a Luminous inverter dongle |
| **Analytics** | Dataset distribution charts, scatter plots, data table |
| **System Info** | Architecture diagram, MODBUS register map, model details |

### Alert Levels

| Level | Remaining Cycles | Action |
|-------|-----------------|--------|
| ✅ Healthy  | > 20,000 | No action needed |
| 👁 Watch   | 8,000–20,000 | Schedule inspection |
| ⚠️ Warning  | 2,000–8,000  | Plan replacement |
| 🚨 Critical | < 2,000      | Replace immediately |

---

## 🤖 ML Model Details

| Item | Detail |
|------|--------|
| RUL Model | Random Forest Regressor |
| Alert Model | Random Forest Classifier |
| Training samples | 1,000 synthetic rows |
| Features used | 12 sensor parameters |
| Relay rated life | 100,000 switching cycles |

### Features (from Luminous MODBUS map + relay parameters)

- `temperature` — Reg 3019
- `load_percent` — derived from inverter current
- `mains_voltage` — Reg 3004
- `inverter_current` — Reg 3054
- `grid_frequency` — Reg 3058
- `discharge_current` — Reg 3002
- `switching_cycles` — custom relay register
- `current_spike_freq` — custom relay register
- `humidity`, `dust_level`, `power_cut_freq` — environmental

---

## 📡 MODBUS Register Map Used

| Register | Parameter |
|----------|-----------|
| 3002 | Discharge Current |
| 3004 | Mains Voltage |
| 3019 | Temperature |
| 3045 | Inverter State |
| 3052 | Grid CT Current |
| 3054 | Inverter Current |
| 3058 | Grid Frequency |
| 3059 | Line Current Overload |

> Relay-specific registers (switching cycle count, spike frequency)
> are added as custom extensions to this map as suggested in the
> problem statement.

---

## 🔌 MQTT Simulation

`mqtt_sim/mock_publisher.py` simulates a **Luminous dongle** that:
- Reads inverter data (via MODBUS)
- Publishes to MQTT broker (`broker.hivemq.com`) every 3 seconds
- The dashboard's Live Simulation tab visualizes this stream

To run the MQTT publisher separately:
```bash
pip install paho-mqtt
python mqtt_sim/mock_publisher.py
```

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **Streamlit** — web dashboard
- **Scikit-learn** — Random Forest ML models
- **Plotly** — interactive charts (gauge, radar, scatter)
- **Pandas / NumPy** — data processing
- **Paho-MQTT** — MQTT simulation
- **Joblib** — model serialization

---

## 👥 Team

Built for the **APOGEE Innovation Challenge '26 · BITS Pilani**

**Problem by:** Luminous Power Technologies  
**Mentors:** Deepak (Principal Embedded Engineer) · Antony S (Cloud/Data Scientist)  
**Evaluators:** Ganesh M · Subhash Bansal

---

## 📄 License

This project was built for academic/competition purposes under the
APOGEE '26 challenge. Problem statement is confidential property of
Luminous Power Technologies.
