"""
generate_dataset.py
Generates a synthetic relay health dataset for training the RUL model.
Features are based on Luminous MODBUS map + relay-specific parameters.
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 500

def generate_data(n=N):
    temperature       = np.random.uniform(25, 95, n)
    load_percent      = np.random.uniform(10, 110, n)
    mains_voltage     = np.random.uniform(180, 260, n)
    inverter_current  = np.random.uniform(1, 30, n)
    grid_frequency    = np.random.uniform(48, 52, n)
    discharge_current = np.random.uniform(1, 25, n)

    switching_cycles   = np.random.randint(500, 100_000, n)
    relay_rated_life   = 100_000
    current_spike_freq = np.random.uniform(0, 20, n)
    humidity           = np.random.uniform(20, 95, n)
    dust_level         = np.random.uniform(0, 10, n)
    power_cut_freq     = np.random.uniform(0, 15, n)

    life_consumed_pct = (switching_cycles / relay_rated_life) * 100

    stress = (
        0.30 * (temperature / 95) +
        0.20 * (load_percent / 110) +
        0.15 * (current_spike_freq / 20) +
        0.10 * (humidity / 95) +
        0.10 * (dust_level / 10) +
        0.10 * (power_cut_freq / 15) +
        0.05 * (life_consumed_pct / 100)
    )

    base_remaining     = relay_rated_life - switching_cycles
    degradation_factor = 1 + (stress * 2.5)
    rul_cycles         = np.clip(base_remaining / degradation_factor, 0, relay_rated_life)

    alert = np.where(rul_cycles > 20000, 0,
             np.where(rul_cycles > 8000,  1,
             np.where(rul_cycles > 2000,  2, 3)))

    df = pd.DataFrame({
        "temperature":        temperature,
        "load_percent":       load_percent,
        "mains_voltage":      mains_voltage,
        "inverter_current":   inverter_current,
        "grid_frequency":     grid_frequency,
        "discharge_current":  discharge_current,
        "switching_cycles":   switching_cycles,
        "current_spike_freq": current_spike_freq,
        "humidity":           humidity,
        "dust_level":         dust_level,
        "power_cut_freq":     power_cut_freq,
        "life_consumed_pct":  life_consumed_pct,
        "stress_score":       stress,
        "rul_cycles":         rul_cycles.astype(int),
        "alert_level":        alert,
    })
    return df

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/relay_dataset.csv", index=False)
    print(f"Dataset generated: {len(df)} rows -> data/relay_dataset.csv")
    print(df.describe().round(2))
