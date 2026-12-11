"""
realtime_server.py
===================
Small local API that backs the new "Realtime Data & Retrain" navbar module
in the React dashboard. It does exactly two jobs, matching the PoC shown in
the bootcamp slide deck ("Predictive Maintenance (PoC) - Local / Simulation
Mode"):

  1. POST /api/readings  -> appends one new sensor reading to
     induction_motor_predictive_maintenance_dummy_data.csv (the SAME csv the
     training pipeline already reads from - nothing is duplicated/mocked).

  2. POST /api/train      -> re-runs the EXISTING training pipeline, in order,
     exactly as documented in README.md:
         01_feature_engineering.py -> 02_train_anomaly.py ->
         03_train_rul.py -> 04_train_failure_mode.py ->
         export_dashboard_data.py
     then copies the freshly exported dashboard_data.json into
     dashboard-app/src/ (and dashboard-app/public/) so the React app picks up
     the retrained numbers on next reload.

Nothing about the four training scripts themselves is changed - this file
only *invokes* them with subprocess, the same way a person would type the
commands from README.md Part A4/A5/A6 by hand.

Run with:
    pip install flask flask-cors
    python realtime_server.py
It listens on http://localhost:5001. The Vite dev server is configured
(see dashboard-app/vite.config.js) to proxy /api/* requests here, so the
frontend just calls fetch("/api/...") with no CORS setup needed.
"""

import csv
import math
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "induction_motor_predictive_maintenance_dummy_data.csv"
DASHBOARD_JSON = BASE_DIR / "dashboard_data.json"
FRONTEND_SRC_JSON = BASE_DIR / "dashboard-app" / "src" / "dashboard_data.json"
FRONTEND_PUBLIC_JSON = BASE_DIR / "dashboard-app" / "public" / "dashboard_data.json"

# The exact pipeline order from README.md Part A4 + A5.
PIPELINE_SCRIPTS = [
    "01_feature_engineering.py",
    "02_train_anomaly.py",
    "03_train_rul.py",
    "04_train_failure_mode.py",
    "export_dashboard_data.py",
]

CSV_COLUMNS = [
    "timestamp", "machine_id", "operating_hours", "current_R_A", "current_S_A",
    "current_T_A", "current_avg_A", "current_imbalance_pct", "voltage_avg_V",
    "temperature_winding_C", "temperature_ambient_C", "vibration_x_g",
    "vibration_y_g", "vibration_z_g", "vibration_rms_g", "rpm", "torque_Nm",
    "audio_level_dB", "discharge_pressure_bar", "health_status",
    "failure_mode", "RUL_days", "is_censored",
]

VALID_HEALTH_STATUS = {"Normal", "Warning", "Critical", "Failure"}
VALID_FAILURE_MODE = {"none", "rotor_bar_break", "shaft_misalignment_unbalance", "bearing_wear"}

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# In-memory training-job state (single job at a time is enough for a bootcamp
# PoC - polled by the frontend every ~1.5s while a training run is going).
# ---------------------------------------------------------------------------
_job_lock = threading.Lock()
_job_state = {
    "status": "idle",       # idle | running | success | error
    "log": [],
    "current_step": None,
    "started_at": None,
    "finished_at": None,
}


def _reset_job():
    _job_state.update({
        "status": "running",
        "log": [],
        "current_step": None,
        "started_at": time.time(),
        "finished_at": None,
    })


def _append_log(line: str):
    with _job_lock:
        _job_state["log"].append(line)


def _read_last_row(machine_id: str):
    """Return the last CSV row for a machine as a dict, or None if it has no
    history yet. Reads with the csv module (not pandas) to stay lightweight
    since this can be called on every reading submission."""
    last = None
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["machine_id"] == machine_id:
                last = row
    return last


def _known_machine_ids():
    ids = set()
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.add(row["machine_id"])
    return sorted(ids)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/machines")
def machines():
    """List every machine id plus its last known reading, so the frontend
    can prefill the realtime sliders with sensible current values instead of
    starting from zero."""
    ids = _known_machine_ids()
    out = []
    for mid in ids:
        last = _read_last_row(mid)
        if last is None:
            continue
        out.append({
            "id": mid,
            "last_timestamp": last["timestamp"],
            "operating_hours": float(last["operating_hours"]),
            "current_avg_A": float(last["current_avg_A"]),
            "temperature_winding_C": float(last["temperature_winding_C"]),
            "rpm": float(last["rpm"]),
            "vibration_rms_g": float(last["vibration_rms_g"]),
            "torque_Nm": float(last["torque_Nm"]),
            "audio_level_dB": float(last["audio_level_dB"]),
            "health_status": last["health_status"],
        })
    return jsonify({"machines": out})


@app.post("/api/readings")
def add_reading():
    """Append one new realtime reading to the CSV, deriving the columns the
    sliders don't expose directly (three-phase currents, vibration axes,
    RMS, imbalance %) the same way the physical sensors would, and carrying
    forward anything not exposed as a slider (voltage, ambient temp,
    discharge pressure) from that machine's last known reading."""
    body = request.get_json(force=True, silent=True) or {}

    machine_id = body.get("machine_id")
    if machine_id not in _known_machine_ids():
        return jsonify({"error": f"Unknown machine_id '{machine_id}'"}), 400

    try:
        current_A = float(body["current_A"])
        temperature_C = float(body["temperature_C"])
        rpm = float(body["rpm"])
        vibration_g = float(body["vibration_g"])
        torque_Nm = float(body["torque_Nm"])
        audio_level_dB = float(body["audio_level_dB"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Missing/invalid sensor value: {e}"}), 400

    health_status = body.get("health_status", "Normal")
    failure_mode = body.get("failure_mode", "none")
    if health_status not in VALID_HEALTH_STATUS:
        return jsonify({"error": f"health_status must be one of {sorted(VALID_HEALTH_STATUS)}"}), 400
    if failure_mode not in VALID_FAILURE_MODE:
        return jsonify({"error": f"failure_mode must be one of {sorted(VALID_FAILURE_MODE)}"}), 400

    last = _read_last_row(machine_id)

    if last is not None:
        last_ts = datetime.strptime(last["timestamp"], "%Y-%m-%d %H:%M:%S")
        timestamp = last_ts + timedelta(minutes=30)   # same cadence as the historical data
        operating_hours = float(last["operating_hours"]) + 0.5
        voltage_avg_V = float(last["voltage_avg_V"])
        temperature_ambient_C = float(last["temperature_ambient_C"])
        discharge_pressure_bar = float(last["discharge_pressure_bar"])
    else:
        timestamp = datetime.now()
        operating_hours = 0.0
        voltage_avg_V = 380.0
        temperature_ambient_C = 29.0
        discharge_pressure_bar = 3.0

    # Three-phase current: small, fixed per-phase offsets around the
    # single "current_A" slider value, mirroring the ~0.5-1% imbalance
    # already present in the historical dataset.
    current_R_A = round(current_A * 0.997, 3)
    current_S_A = round(current_A * 1.000, 3)
    current_T_A = round(current_A * 1.003, 3)
    current_avg_A = round((current_R_A + current_S_A + current_T_A) / 3, 3)
    current_imbalance_pct = round(
        max(abs(x - current_avg_A) for x in (current_R_A, current_S_A, current_T_A))
        / current_avg_A * 100,
        3,
    ) if current_avg_A else 0.0

    # Vibration axes derived from the single "vibration_g" slider.
    vibration_x_g = round(vibration_g * 0.90, 4)
    vibration_y_g = round(vibration_g * 1.05, 4)
    vibration_z_g = round(vibration_g * 1.00, 4)
    vibration_rms_g = round(
        math.sqrt((vibration_x_g ** 2 + vibration_y_g ** 2 + vibration_z_g ** 2) / 3), 4
    )

    row = {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "machine_id": machine_id,
        "operating_hours": round(operating_hours, 2),
        "current_R_A": current_R_A,
        "current_S_A": current_S_A,
        "current_T_A": current_T_A,
        "current_avg_A": current_avg_A,
        "current_imbalance_pct": current_imbalance_pct,
        "voltage_avg_V": voltage_avg_V,
        "temperature_winding_C": temperature_C,
        "temperature_ambient_C": temperature_ambient_C,
        "vibration_x_g": vibration_x_g,
        "vibration_y_g": vibration_y_g,
        "vibration_z_g": vibration_z_g,
        "vibration_rms_g": vibration_rms_g,
        "rpm": rpm,
        "torque_Nm": torque_Nm,
        "audio_level_dB": audio_level_dB,
        "discharge_pressure_bar": discharge_pressure_bar,
        "health_status": health_status,
        "failure_mode": failure_mode,
        "RUL_days": "",       # unknown for a live/ongoing reading
        "is_censored": 1,     # 1 = right-censored, matches the assert in 01_feature_engineering.py
    }

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writerow(row)

    return jsonify({"ok": True, "row": row})


def _run_pipeline():
    _reset_job()
    try:
        for script in PIPELINE_SCRIPTS:
            with _job_lock:
                _job_state["current_step"] = script
            _append_log(f"$ python {script}")

            proc = subprocess.run(
                [sys.executable, script],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
            )
            if proc.stdout:
                for line in proc.stdout.splitlines():
                    _append_log(line)
            if proc.returncode != 0:
                if proc.stderr:
                    for line in proc.stderr.splitlines():
                        _append_log(line)
                with _job_lock:
                    _job_state["status"] = "error"
                    _job_state["finished_at"] = time.time()
                return

        # Pipeline succeeded end-to-end - propagate the fresh dashboard_data.json
        # to the React app, same as README.md Part A6 ("cp dashboard_data.json
        # dashboard-app/src/dashboard_data.json") done automatically.
        if DASHBOARD_JSON.exists():
            FRONTEND_SRC_JSON.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DASHBOARD_JSON, FRONTEND_SRC_JSON)
            FRONTEND_PUBLIC_JSON.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DASHBOARD_JSON, FRONTEND_PUBLIC_JSON)
            _append_log("Copied dashboard_data.json -> dashboard-app/src/ and dashboard-app/public/")

        with _job_lock:
            _job_state["status"] = "success"
            _job_state["finished_at"] = time.time()
    except Exception as e:  # keep the API alive even if a script crashes hard
        _append_log(f"FATAL: {e}")
        with _job_lock:
            _job_state["status"] = "error"
            _job_state["finished_at"] = time.time()


@app.post("/api/train")
def train():
    with _job_lock:
        if _job_state["status"] == "running":
            return jsonify({"error": "A training run is already in progress"}), 409
    thread = threading.Thread(target=_run_pipeline, daemon=True)
    thread.start()
    return jsonify({"ok": True, "status": "running"})


@app.get("/api/train/status")
def train_status():
    with _job_lock:
        return jsonify(dict(_job_state))


if __name__ == "__main__":
    print(f"Realtime API serving from {BASE_DIR}")
    print("CSV:", CSV_PATH)
    app.run(host="0.0.0.0", port=5001, debug=False)
