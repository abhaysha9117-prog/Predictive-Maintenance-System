import os
import json
import joblib
import pandas as pd

BASE_DIR = "maintenance_web/predictor"
model = joblib.load(os.path.join(BASE_DIR, "random_forest_model.pkl"))

with open(os.path.join(BASE_DIR, "feature_names.json"), "r") as f:
    FEATURE_NAMES = json.load(f)

median_path = os.path.join(BASE_DIR, "feature_medians.json")
if os.path.exists(median_path):
    with open(median_path, "r") as f:
        BASELINES = json.load(f)
else:
    BASELINES = {f: 0.0 for f in FEATURE_NAMES}

# Terminal inputs matching the web interface
cycle = float(input("Enter Machine Cycle (e.g., 145): "))
sensor_4 = float(input("Enter LPT Temperature / sensor_4 (e.g., 1418.0): "))
sensor_11 = float(input("Enter HPC Static Pressure / sensor_11 (e.g., 47.85): "))
sensor_15 = float(input("Enter Bypass Ratio / sensor_15 (e.g., 8.475): "))

# Initialize with healthy training medians
data = {f: float(BASELINES.get(f, 0.0)) for f in FEATURE_NAMES}
data["cycle"] = cycle
if "sensor_4" in data:
    data["sensor_4"] = sensor_4
if "sensor_11" in data:
    data["sensor_11"] = sensor_11
if "sensor_15" in data:
    data["sensor_15"] = sensor_15

input_df = pd.DataFrame([[data[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
prob_failure = model.predict_proba(input_df)[0][1]

if prob_failure >= 0.30:
    print(f"⚠ FAILURE SOON (Risk: {prob_failure:.2%})")
else:
    print(f"✅ NORMAL (Risk: {prob_failure:.2%})")