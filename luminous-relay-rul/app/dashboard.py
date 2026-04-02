"""
dashboard.py  –  Luminous Relay RUL Dashboard
Run:  streamlit run app/dashboard.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import random
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Luminous | Relay Health Monitor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;800&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: #050d1a;
    color: #c9d8f0;
}
.stApp { background: linear-gradient(135deg, #050d1a 0%, #081526 50%, #050d1a 100%); }

/* ── Header ── */
.lum-header {
    background: linear-gradient(90deg, #003087 0%, #0057c8 50%, #003087 100%);
    border-radius: 12px;
    padding: 18px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border: 1px solid #0057c8;
    box-shadow: 0 0 40px rgba(0,87,200,0.3);
}
.lum-title { font-family: 'Rajdhani', sans-serif; font-size: 2rem; font-weight: 700; color: #fff; letter-spacing: 2px; }
.lum-subtitle { font-size: 0.85rem; color: #90b4e8; letter-spacing: 1px; text-transform: uppercase; }
.lum-badge { background: #00c853; color: #000; padding: 4px 14px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; font-family: 'Share Tech Mono', monospace; }

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #0a1628 0%, #0d1e35 100%);
    border: 1px solid #1a3a6b;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: border-color 0.3s;
}
.metric-card:hover { border-color: #0057c8; }
.metric-value { font-family: 'Share Tech Mono', monospace; font-size: 2rem; font-weight: 700; }
.metric-label { font-size: 0.75rem; color: #7a9cc8; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.metric-sub { font-size: 0.7rem; color: #4a7aaa; margin-top: 2px; font-family: 'Share Tech Mono', monospace; }

/* ── Alert banners ── */
.alert-ok       { background: linear-gradient(90deg,#003320,#004d2e); border-left: 4px solid #00c853; border-radius:8px; padding:14px 20px; margin:8px 0; }
.alert-watch    { background: linear-gradient(90deg,#1a2a00,#2a3f00); border-left: 4px solid #aeea00; border-radius:8px; padding:14px 20px; margin:8px 0; }
.alert-warning  { background: linear-gradient(90deg,#2a1a00,#3f2a00); border-left: 4px solid #ff9100; border-radius:8px; padding:14px 20px; margin:8px 0; }
.alert-critical { background: linear-gradient(90deg,#2a0000,#3f0000); border-left: 4px solid #ff1744; border-radius:8px; padding:14px 20px; margin:8px 0; animation: pulse 1.5s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.7} }

.alert-title { font-family:'Rajdhani',sans-serif; font-size:1.2rem; font-weight:700; }
.alert-body  { font-size:0.85rem; color:#aac4e0; margin-top:4px; }

/* ── Section headers ── */
.section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #5b9bd5;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 1px solid #1a3a6b;
    padding-bottom: 6px;
    margin-bottom: 16px;
}

/* ── Sliders & widgets ── */
[data-testid="stSlider"] > div > div { background: #1a3a6b !important; }
.stSlider [data-baseweb="slider"] div { background: #0057c8 !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #06101f 0%, #081526 100%) !important;
    border-right: 1px solid #1a3a6b;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Rajdhani', sans-serif;
    color: #5b9bd5;
    letter-spacing: 1px;
}

/* ── Streamlit overrides ── */
h1,h2,h3 { font-family: 'Rajdhani', sans-serif !important; }
.stButton > button {
    background: linear-gradient(90deg, #003087, #0057c8);
    color: white; border: none; border-radius: 8px;
    font-family: 'Rajdhani', sans-serif; font-weight: 600;
    letter-spacing: 1px; padding: 10px 24px;
    transition: all 0.2s;
}
.stButton > button:hover { background: linear-gradient(90deg, #0057c8, #0080ff); transform: translateY(-1px); }

div[data-testid="stTabs"] button {
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.95rem !important;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)

# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reg_path  = os.path.join(base, "model", "rul_regressor.pkl")
    clf_path  = os.path.join(base, "model", "alert_classifier.pkl")
    feat_path = os.path.join(base, "model", "features.pkl")

    if not os.path.exists(reg_path):
        return None, None, None
    return (joblib.load(reg_path),
            joblib.load(clf_path),
            joblib.load(feat_path))

reg, clf, FEATURES = load_models()

# ── Helpers ────────────────────────────────────────────────────────────────────
ALERT_META = {
    0: ("✅ HEALTHY",    "alert-ok",       "#00c853", "Relay operating normally. No action required."),
    1: ("👁 WATCH",      "alert-watch",    "#aeea00", "Early degradation detected. Schedule inspection within 30 days."),
    2: ("⚠ WARNING",    "alert-warning",  "#ff9100", "Significant wear detected. Plan replacement within 2 weeks."),
    3: ("🚨 CRITICAL",   "alert-critical", "#ff1744", "Imminent failure risk! Replace relay immediately."),
}

def predict(inputs: dict):
    if reg is None:
        return None, None
    X = pd.DataFrame([inputs])[FEATURES]
    rul   = max(0, int(reg.predict(X)[0]))
    alert = int(clf.predict(X)[0])
    return rul, alert

def rul_to_days(rul_cycles, power_cut_freq):
    """Estimate days based on switching frequency."""
    cuts_per_day = max(1, power_cut_freq)
    return max(0, int(rul_cycles / cuts_per_day))

def health_pct(rul_cycles, rated=100_000):
    return min(100, max(0, round(rul_cycles / rated * 100, 1)))

# ── Session state for live sim ─────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "sim_running" not in st.session_state:
    st.session_state.sim_running = False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="lum-header">
  <div>
    <div class="lum-title">⚡ LUMINOUS  &nbsp;|&nbsp;  RELAY HEALTH MONITOR</div>
    <div class="lum-subtitle">Predictive Maintenance · APOGEE Innovation Challenge '26 · BITS Pilani</div>
  </div>
  <div class="lum-badge">● LIVE SYSTEM</div>
</div>
""", unsafe_allow_html=True)

# ── Model missing warning ──────────────────────────────────────────────────────
if reg is None:
    st.error("⚠️ Models not found! Run `python model/train_model.py` first, then refresh.")
    st.info("👉 Open a terminal in the project folder and run:\n```\npython model/train_model.py\n```")
    st.stop()

# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Input panel
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🎛 SENSOR INPUTS")
    st.markdown("*(Simulates MODBUS register values)*")
    st.markdown("---")

    st.markdown("**📡 MODBUS — Inverter Data**")
    temperature      = st.slider("Temperature (°C)",        25, 95,  55, help="Reg 3019")
    load_percent     = st.slider("Load (%)",                10, 110, 65, help="Derived from Inv Current")
    mains_voltage    = st.slider("Mains Voltage (V)",      180, 260, 220, help="Reg 3004")
    inverter_current = st.slider("Inverter Current (A)",     1, 30,  12, help="Reg 3054")
    grid_frequency   = st.slider("Grid Frequency (Hz)",     48, 52,  50, help="Reg 3058", step=1)
    discharge_current= st.slider("Discharge Current (A)",    1, 25,  10, help="Reg 3002")

    st.markdown("---")
    st.markdown("**🔩 Relay-Specific Parameters**")
    switching_cycles  = st.slider("Switching Cycles Done", 500, 100_000, 45_000, step=500)
    current_spike_freq= st.slider("Current Spikes/Day",      0, 20,    5)
    humidity          = st.slider("Humidity (%RH)",         20, 95,   55)
    dust_level        = st.slider("Dust Level (0–10)",       0, 10,    4)
    power_cut_freq    = st.slider("Power Cuts/Day",          0, 15,    4)

    st.markdown("---")
    if st.button("🔮  PREDICT NOW", use_container_width=True):
        st.session_state.predict_clicked = True

life_consumed_pct = (switching_cycles / 100_000) * 100

inputs = {
    "temperature": temperature, "load_percent": load_percent,
    "mains_voltage": mains_voltage, "inverter_current": inverter_current,
    "grid_frequency": grid_frequency, "discharge_current": discharge_current,
    "switching_cycles": switching_cycles, "current_spike_freq": current_spike_freq,
    "humidity": humidity, "dust_level": dust_level,
    "power_cut_freq": power_cut_freq, "life_consumed_pct": life_consumed_pct,
}

rul, alert = predict(inputs)
days_left  = rul_to_days(rul, power_cut_freq)
health     = health_pct(rul)

# ════════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔴 Live Simulation", "📈 Analytics", "ℹ️ System Info"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    alert_label, alert_cls, alert_color, alert_msg = ALERT_META[alert]

    # Alert banner
    st.markdown(f"""
    <div class="{alert_cls}">
      <div class="alert-title" style="color:{alert_color}">{alert_label}</div>
      <div class="alert-body">{alert_msg}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── KPI row ──
    c1, c2, c3, c4 = st.columns(4)

    def kpi(col, value, label, sub, color="#5b9bd5"):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:{color}">{value}</div>
          <div class="metric-label">{label}</div>
          <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    kpi(c1, f"{rul:,}",    "Remaining Cycles",   "RUL Estimate",      alert_color)
    kpi(c2, f"{days_left}", "Days Remaining",     f"@ {power_cut_freq:.0f} cuts/day", "#5b9bd5")
    kpi(c3, f"{health}%",  "Relay Health",       f"Life consumed: {life_consumed_pct:.1f}%",
        "#00c853" if health>50 else "#ff9100" if health>20 else "#ff1744")
    kpi(c4, f"{temperature}°C", "Temperature",   "Current reading",
        "#00c853" if temperature<60 else "#ff9100" if temperature<80 else "#ff1744")

    st.markdown("<br>", unsafe_allow_html=True)

    col_g, col_b = st.columns([1, 1])

    # ── Gauge ──
    with col_g:
        st.markdown('<div class="section-title">Health Gauge</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=health,
            delta={"reference": 50, "valueformat": ".1f"},
            title={"text": "Relay Health %", "font": {"color": "#c9d8f0", "family": "Rajdhani"}},
            number={"suffix": "%", "font": {"color": "#c9d8f0", "family": "Share Tech Mono"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#5b9bd5", "tickfont": {"color": "#5b9bd5"}},
                "bar": {"color": alert_color},
                "bgcolor": "#0a1628",
                "bordercolor": "#1a3a6b",
                "steps": [
                    {"range": [0, 20],   "color": "#2a0000"},
                    {"range": [20, 40],  "color": "#2a1a00"},
                    {"range": [40, 70],  "color": "#1a2a00"},
                    {"range": [70, 100], "color": "#003320"},
                ],
                "threshold": {"line": {"color": "#ff1744", "width": 3}, "value": 20},
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#c9d8f0"}, height=280, margin=dict(l=20,r=20,t=40,b=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    # ── Stress radar ──
    with col_b:
        st.markdown('<div class="section-title">Stress Factors</div>', unsafe_allow_html=True)
        categories = ["Temp", "Load", "Spikes", "Humidity", "Dust", "Power Cuts"]
        vals = [
            temperature/95*100,
            load_percent/110*100,
            current_spike_freq/20*100,
            humidity/95*100,
            dust_level/10*100,
            power_cut_freq/15*100,
        ]
        fig_radar = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor=f"rgba(0,87,200,0.2)",
            line=dict(color="#0057c8", width=2),
            marker=dict(color=alert_color, size=6),
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100], tickfont=dict(color="#5b9bd5"), gridcolor="#1a3a6b"),
                angularaxis=dict(tickfont=dict(color="#c9d8f0"), gridcolor="#1a3a6b"),
            ),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d8f0", family="Exo 2"),
            showlegend=False, height=280, margin=dict(l=30,r=30,t=30,b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Recommendations ──
    st.markdown('<div class="section-title">Recommendations</div>', unsafe_allow_html=True)
    recs = []
    if temperature > 75: recs.append("🌡️ **High temperature** detected — improve ventilation or add cooling.")
    if load_percent > 90: recs.append("⚡ **Overload** condition — reduce connected load immediately.")
    if humidity > 80:     recs.append("💧 **High humidity** — check for moisture ingress or sealing issues.")
    if dust_level > 7:    recs.append("🌫️ **High dust** — clean relay contacts and enclosure.")
    if current_spike_freq>10: recs.append("⚡ **Frequent current spikes** — add surge protection or soft starters.")
    if switching_cycles>80000: recs.append("🔁 **High cycle count** — relay nearing end of rated life; plan replacement.")
    if not recs:          recs.append("✅ All parameters within acceptable range. Continue monitoring.")
    for r in recs:
        st.markdown(f"> {r}")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: LIVE SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Live Data Simulation (MQTT Mock Stream)</div>', unsafe_allow_html=True)
    st.info("Simulates real-time data arriving from a Luminous inverter dongle via MQTT → Cloud pipeline.")

    col_btn1, col_btn2, _ = st.columns([1,1,4])
    start = col_btn1.button("▶  Start Stream")
    stop  = col_btn2.button("⏹  Stop")

    if start: st.session_state.sim_running = True
    if stop:  st.session_state.sim_running = False

    placeholder = st.empty()
    chart_ph    = st.empty()

    if st.session_state.sim_running:
        for _ in range(30):  # 30 ticks
            if not st.session_state.sim_running:
                break

            sim = {
                "temperature":        random.uniform(40, 85),
                "load_percent":       random.uniform(30, 100),
                "mains_voltage":      random.uniform(200, 240),
                "inverter_current":   random.uniform(3, 20),
                "grid_frequency":     random.uniform(49.5, 50.5),
                "discharge_current":  random.uniform(3, 18),
                "switching_cycles":   random.randint(20000, 85000),
                "current_spike_freq": random.uniform(0, 12),
                "humidity":           random.uniform(30, 75),
                "dust_level":         random.uniform(1, 7),
                "power_cut_freq":     random.uniform(1, 10),
            }
            sim["life_consumed_pct"] = sim["switching_cycles"] / 100_000 * 100

            sim_rul, sim_alert = predict(sim)
            sim_health = health_pct(sim_rul)
            sim_label, _, sim_color, _ = ALERT_META[sim_alert]

            ts = datetime.now().strftime("%H:%M:%S")
            st.session_state.history.append({
                "time": ts, "rul": sim_rul, "health": sim_health,
                "temp": round(sim["temperature"], 1),
                "load": round(sim["load_percent"], 1),
                "alert": sim_alert,
            })
            if len(st.session_state.history) > 40:
                st.session_state.history.pop(0)

            with placeholder.container():
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("RUL Cycles", f"{sim_rul:,}")
                mc2.metric("Health",     f"{sim_health}%")
                mc3.metric("Temp",       f"{sim['temperature']:.1f}°C")
                mc4.metric("Alert",      sim_label)

            if len(st.session_state.history) > 2:
                df_h = pd.DataFrame(st.session_state.history)
                fig_live = go.Figure()
                fig_live.add_trace(go.Scatter(x=df_h["time"], y=df_h["health"], mode="lines+markers",
                    name="Health %", line=dict(color="#0057c8", width=2), marker=dict(size=5)))
                fig_live.add_trace(go.Scatter(x=df_h["time"], y=df_h["temp"], mode="lines",
                    name="Temp °C", line=dict(color="#ff9100", width=1.5, dash="dot")))
                fig_live.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(6,16,31,0.8)",
                    font=dict(color="#c9d8f0", family="Exo 2"),
                    xaxis=dict(gridcolor="#1a3a6b", title="Time"),
                    yaxis=dict(gridcolor="#1a3a6b", title="Value"),
                    legend=dict(bgcolor="rgba(0,0,0,0)"),
                    margin=dict(l=0,r=0,t=30,b=0), height=280,
                    title=dict(text="Live Relay Health Stream", font=dict(family="Rajdhani", size=16))
                )
                chart_ph.plotly_chart(fig_live, use_container_width=True)

            time.sleep(1.2)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">Dataset Analytics</div>', unsafe_allow_html=True)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "relay_dataset.csv")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_dist = px.histogram(df, x="rul_cycles", nbins=30, color_discrete_sequence=["#0057c8"],
                title="RUL Distribution", template="plotly_dark")
            fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(6,16,31,0.8)",
                font=dict(family="Exo 2"), title_font_family="Rajdhani")
            st.plotly_chart(fig_dist, use_container_width=True)

        with col_b:
            alert_counts = df["alert_level"].value_counts().sort_index()
            labels = ["Healthy", "Watch", "Warning", "Critical"]
            colors = ["#00c853","#aeea00","#ff9100","#ff1744"]
            fig_pie = go.Figure(go.Pie(
                labels=[labels[i] for i in alert_counts.index],
                values=alert_counts.values,
                marker=dict(colors=[colors[i] for i in alert_counts.index]),
                hole=0.5,
            ))
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#c9d8f0", family="Exo 2"),
                title=dict(text="Alert Level Distribution", font=dict(family="Rajdhani")),
                legend=dict(bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_pie, use_container_width=True)

        fig_scatter = px.scatter(df, x="switching_cycles", y="rul_cycles",
            color="temperature", color_continuous_scale="RdYlGn_r",
            size="load_percent", opacity=0.6,
            labels={"switching_cycles":"Cycles Done","rul_cycles":"RUL","temperature":"Temp °C"},
            title="Switching Cycles vs RUL (size=Load, color=Temp)",
            template="plotly_dark")
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(6,16,31,0.8)",
            font=dict(family="Exo 2"), title_font_family="Rajdhani")
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("**Dataset Sample**")
        st.dataframe(df.sample(10).reset_index(drop=True).style.background_gradient(
            subset=["rul_cycles","stress_score"], cmap="RdYlGn"), use_container_width=True)
    else:
        st.warning("Dataset not found. Run `python model/train_model.py` first.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: SYSTEM INFO
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">System Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                    LUMINOUS RELAY RUL SYSTEM                    │
    ├──────────────────┬──────────────────────┬───────────────────────┤
    │   EDGE LAYER     │   COMMUNICATION      │   CLOUD/SERVER LAYER  │
    │                  │                      │                       │
    │  Inverter/UPS    │   MODBUS RTU         │   MQTT Broker         │
    │  ├ Relay Temp    │   (9600 bps, 8N1)    │   ↓                   │
    │  ├ Cycle Count   │   ↓                  │   ML Model (RUL)      │
    │  ├ Load %        │   Dongle/Gateway     │   ↓                   │
    │  └ Curr Spike    │   ↓                  │   Dashboard (this)    │
    │                  │   MQTT Publish       │   ↓                   │
    │  LED / Buzzer    │   (HiveMQ Broker)    │   Alert → Mobile App  │
    │  Pre-alarm       │                      │                       │
    └──────────────────┴──────────────────────┴───────────────────────┘
    ```
    """)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**MODBUS Register Map Used**")
        modbus_data = {
            "Register": ["3002","3003","3004","3019","3020","3045","3052","3053","3054","3058","3059"],
            "Parameter": ["Discharge Current","Charging Current","Mains Voltage","Temperature",
                          "System State","Inverter State","Grid CT Current","Inv Voltage",
                          "Inverter Current","Grid Frequency","Line Current Overload"],
        }
        st.dataframe(pd.DataFrame(modbus_data), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**ML Model Info**")
        st.markdown("""
        | Item | Detail |
        |------|--------|
        | RUL Model | Random Forest Regressor |
        | Alert Model | Random Forest Classifier |
        | Training samples | 1,000 (synthetic) |
        | Features | 12 sensor parameters |
        | Rated relay life | 100,000 switching cycles |
        | Alert thresholds | >20k OK · >8k WATCH · >2k WARN |
        | Protocol | MODBUS RTU → MQTT |
        """)

    st.markdown('<div class="section-title">Team</div>', unsafe_allow_html=True)
    st.markdown("""
    > **APOGEE Innovation Challenge · APOGEE'26 · BITS Pilani**  
    > Problem by: **Luminous Power Technologies**  
    > Mentors: Deepak (Embedded) · Antony S (Cloud/Data Science)  
    > Evaluators: Ganesh M · Subhash Bansal
    """)
