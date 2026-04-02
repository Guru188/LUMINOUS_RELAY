"""
train_model.py
Trains a Random Forest Regressor to predict Remaining Useful Life (RUL)
of inverter relays. Also trains a classifier for alert level.
Run this ONCE before launching the dashboard.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib

from data.generate_dataset import generate_data

FEATURES = [
    "temperature", "load_percent", "mains_voltage", "inverter_current",
    "grid_frequency", "discharge_current", "switching_cycles",
    "current_spike_freq", "humidity", "dust_level",
    "power_cut_freq", "life_consumed_pct",
]

def train():
    print("Generating dataset...")
    df = generate_data(n=1000)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/relay_dataset.csv", index=False)

    X = df[FEATURES]
    y_rul   = df["rul_cycles"]
    y_alert = df["alert_level"]

    X_train, X_test, yr_train, yr_test, ya_train, ya_test = train_test_split(
        X, y_rul, y_alert, test_size=0.2, random_state=42
    )

    print("Training RUL Regressor...")
    reg = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    reg.fit(X_train, yr_train)
    yr_pred = reg.predict(X_test)
    mae = mean_absolute_error(yr_test, yr_pred)
    print(f"  RUL MAE: {mae:.0f} cycles")

    print("Training Alert Classifier...")
    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, ya_train)
    ya_pred = clf.predict(X_test)
    acc = accuracy_score(ya_test, ya_pred)
    print(f"  Alert Accuracy: {acc*100:.1f}%")

    os.makedirs("model", exist_ok=True)
    joblib.dump(reg, "model/rul_regressor.pkl")
    joblib.dump(clf, "model/alert_classifier.pkl")
    joblib.dump(FEATURES, "model/features.pkl")
    print("Models saved to model/")

    importances = pd.Series(reg.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nTop feature importances (RUL):")
    print(importances.round(3).to_string())

if __name__ == "__main__":
    train()
    print("\nTraining complete! You can now run the dashboard.")
