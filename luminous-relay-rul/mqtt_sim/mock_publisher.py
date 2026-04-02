"""
mock_publisher.py
Simulates a Luminous dongle publishing inverter data via MQTT.
Runs independently in the background; the dashboard subscribes to it.
Requires: pip install paho-mqtt
"""

import json
import time
import random
import threading

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

BROKER   = "broker.hivemq.com"   # free public broker for demo
PORT     = 1883
TOPIC    = "luminous/inverter/relay_data"
INTERVAL = 3   # seconds between publishes

def generate_reading():
    return {
        "timestamp":          time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device_id":          "INV-DEMO-001",
        "temperature":        round(random.uniform(35, 85), 1),
        "load_percent":       round(random.uniform(20, 100), 1),
        "mains_voltage":      round(random.uniform(200, 240), 1),
        "inverter_current":   round(random.uniform(2, 20), 2),
        "grid_frequency":     round(random.uniform(49.5, 50.5), 2),
        "discharge_current":  round(random.uniform(2, 18), 2),
        "switching_cycles":   random.randint(10000, 80000),
        "current_spike_freq": round(random.uniform(0, 15), 1),
        "humidity":           round(random.uniform(30, 80), 1),
        "dust_level":         round(random.uniform(1, 8), 1),
        "power_cut_freq":     round(random.uniform(0, 10), 1),
    }

def publish_loop(client):
    while True:
        payload = generate_reading()
        client.publish(TOPIC, json.dumps(payload))
        print(f"[MQTT] Published: temp={payload['temperature']}°C  load={payload['load_percent']}%  cycles={payload['switching_cycles']}")
        time.sleep(INTERVAL)

def run():
    if not MQTT_AVAILABLE:
        print("paho-mqtt not installed. Run: pip install paho-mqtt")
        print("Simulating to console instead...\n")
        while True:
            print(json.dumps(generate_reading(), indent=2))
            time.sleep(INTERVAL)
        return

    client = mqtt.Client()
    client.connect(BROKER, PORT, 60)
    client.loop_start()
    print(f"[MQTT] Publishing to {BROKER}/{TOPIC} every {INTERVAL}s")
    publish_loop(client)

if __name__ == "__main__":
    run()
