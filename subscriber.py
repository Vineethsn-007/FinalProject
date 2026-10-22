import paho.mqtt.client as mqtt
import json
import sqlite3
from datetime import datetime

DB_PATH = "telemetry.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT,
            topic TEXT,
            payload TEXT,
            received_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def on_connect(client, userdata, flags, rc):
    print(f"Connected with result code {rc}")
    client.subscribe("iot/#")

def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode()
        data = json.loads(payload)
        device_id = data.get("device_id", "unknown")
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = str(msg.payload)
        device_id = "unknown"

    print(f"[{msg.topic}] {payload}")

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO telemetry (device_id, topic, payload, received_at) VALUES (?, ?, ?, ?)",
        (device_id, msg.topic, payload, datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect("localhost", 1883, 60)
    client.loop_forever()