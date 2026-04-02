"""
run.py  –  One-click launcher for the Luminous Relay RUL Dashboard.
Usage:  python run.py
  1. Trains models if not already trained
  2. Launches Streamlit (browser opens automatically)
"""

import os
import sys
import subprocess
import time

BASE = os.path.dirname(os.path.abspath(__file__))

def check_models():
    return os.path.exists(os.path.join(BASE, "model", "rul_regressor.pkl"))

def train():
    print("=" * 55)
    print("  Training ML models (first-time setup)...")
    print("=" * 55)
    result = subprocess.run(
        [sys.executable, os.path.join(BASE, "model", "train_model.py")],
        cwd=BASE
    )
    if result.returncode != 0:
        print("\nTraining failed. Make sure dependencies are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    print("\nModels trained successfully!\n")

def launch():
    print("=" * 55)
    print("  Launching Luminous Relay Health Dashboard...")
    print("  Browser will open automatically.")
    print("  Press Ctrl+C to stop.")
    print("=" * 55)
    dashboard = os.path.join(BASE, "app", "dashboard.py")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", dashboard,
        "--server.port", "8501",
        "--browser.serverAddress", "localhost",
        "--server.headless", "false",
        "--theme.base", "dark",
        "--theme.primaryColor", "#0057c8",
        "--theme.backgroundColor", "#050d1a",
        "--theme.secondaryBackgroundColor", "#0a1628",
        "--theme.textColor", "#c9d8f0",
    ], cwd=BASE)

if __name__ == "__main__":
    os.chdir(BASE)
    if not check_models():
        train()
    else:
        print("Models already trained. Skipping training.\n")
    launch()
