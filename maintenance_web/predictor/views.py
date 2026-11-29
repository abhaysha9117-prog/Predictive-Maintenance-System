import os
import json
import joblib
import pandas as pd
from django.shortcuts import render
from django.conf import settings

PREDICTOR_DIR = os.path.join(settings.BASE_DIR, "predictor")
MODEL_PATH = os.path.join(PREDICTOR_DIR, "random_forest_model.pkl")
FEATURE_PATH = os.path.join(PREDICTOR_DIR, "feature_names.json")
MEDIAN_PATH = os.path.join(PREDICTOR_DIR, "feature_medians.json")

# Load trained model and feature schema
model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as f:
    FEATURE_NAMES = json.load(f)

# Realistic NASA C-MAPSS FD001 baseline medians (fallback if feature_medians.json is absent)
DEFAULT_BASELINES = {
    "cycle": 100.0,
    "setting_1": 0.0,
    "setting_2": 0.0,
    "setting_3": 100.0,
    "sensor_2": 642.65,
    "sensor_3": 1590.10,
    "sensor_4": 1408.00,
    "sensor_5": 14.62,
    "sensor_6": 21.61,
    "sensor_7": 553.40,
    "sensor_8": 2388.09,
    "sensor_9": 9065.00,
    "sensor_11": 47.51,
    "sensor_12": 521.45,
    "sensor_13": 2388.09,
    "sensor_14": 8140.50,
    "sensor_15": 8.438,
    "sensor_16": 0.03,
    "sensor_17": 393.0,
    "sensor_20": 38.83,
    "sensor_21": 23.29,
}

if os.path.exists(MEDIAN_PATH):
    with open(MEDIAN_PATH, "r") as f:
        loaded_medians = json.load(f)
    BASELINES = {**DEFAULT_BASELINES, **loaded_medians}
else:
    BASELINES = DEFAULT_BASELINES


def _normalize(value, low, high):
    """Normalize a sensor reading to a 0-100 health stress scale for visualization."""
    if high == low:
        return 50.0
    pct = ((value - low) / (high - low)) * 100.0
    return round(max(5.0, min(100.0, pct)), 1)


def home(request):
    context = {
        "result": None,
        "status_level": None,
        "risk": None,
        "recommendation": None,
        "error": None,
        "form_data": {
            "cycle": "",
            "temperature": "",
            "pressure": "",
            "vibration": "",
        },
        "chart_data": None,
    }

    if request.method == "POST":
        raw_cycle = request.POST.get("cycle", "").strip()
        raw_temp = request.POST.get("temperature", "").strip()
        raw_press = request.POST.get("pressure", "").strip()
        raw_vib = request.POST.get("vibration", "").strip()

        context["form_data"] = {
            "cycle": raw_cycle,
            "temperature": raw_temp,
            "pressure": raw_press,
            "vibration": raw_vib,
        }

        try:
            cycle = float(raw_cycle)
            temperature = float(raw_temp)   # Mapped to sensor_4 (LPT Outlet Temp, °R)
            pressure = float(raw_press)       # Mapped to sensor_11 (HPC Static Pressure, psia)
            vibration = float(raw_vib)        # Mapped to sensor_15 (Bypass / Oscillation Ratio)

            if cycle < 0:
                raise ValueError("Machine Cycle cannot be negative.")

            # Populate all model features with realistic training medians
            data = {feat: float(BASELINES.get(feat, 0.0)) for feat in FEATURE_NAMES}

            # Apply user telemetry to top C-MAPSS degradation indicators
            if "cycle" in data:
                data["cycle"] = cycle
            if "sensor_4" in data:
                data["sensor_4"] = temperature
            if "sensor_11" in data:
                data["sensor_11"] = pressure
            if "sensor_15" in data:
                data["sensor_15"] = vibration

            # Backward compatibility only if an older RUL-included model is still loaded
            if "RUL" in data:
                data["RUL"] = max(0.0, 210.0 - cycle)

            input_df = pd.DataFrame(
                [[data[f] for f in FEATURE_NAMES]],
                columns=FEATURE_NAMES
            )

            prob_failure = float(model.predict_proba(input_df)[0][1])
            risk = round(prob_failure * 100, 2)
            THRESHOLD = 0.30

            if prob_failure >= THRESHOLD:
                status_level = "danger"
                result = f"FAILURE SOON (Risk: {risk}%)"
                recommendation = (
                    "Immediate maintenance inspection recommended. Elevated thermal/pressure "
                    "degradation exceeds the 30% early-warning safety threshold (estimated RUL ≤ 30 cycles)."
                )
            elif prob_failure >= 0.15:
                status_level = "warning"
                result = f"ELEVATED WATCH (Risk: {risk}%)"
                recommendation = (
                    "Early wear detected. Increase sensor polling frequency and schedule preventive "
                    "servicing during the next planned maintenance window."
                )
            else:
                status_level = "normal"
                result = f"NORMAL OPERATION (Risk: {risk}%)"
                recommendation = (
                    "All monitored telemetry parameters remain within healthy operating bounds. "
                    "Continue standard scheduled monitoring."
                )

            context.update({
                "result": result,
                "status_level": status_level,
                "risk": risk,
                "recommendation": recommendation,
                "chart_data": {
                    "risk": risk,
                    "safe": round(100.0 - risk, 2),
                    "stress_labels": [
                        "Operational Age (Cycle)",
                        "LPT Temperature (Sensor 4)",
                        "HPC Static Pressure (Sensor 11)",
                        "Bypass / Vibration (Sensor 15)",
                    ],
                    "current_stress": [
                        _normalize(cycle, 1.0, 220.0),
                        _normalize(temperature, 1390.0, 1440.0),
                        _normalize(pressure, 46.9, 48.5),
                        _normalize(vibration, 8.35, 8.56),
                    ],
                    "baseline_stress": [
                        _normalize(BASELINES["cycle"], 1.0, 220.0),
                        _normalize(BASELINES["sensor_4"], 1390.0, 1440.0),
                        _normalize(BASELINES["sensor_11"], 46.9, 48.5),
                        _normalize(BASELINES["sensor_15"], 8.35, 8.56),
                    ],
                },
            })

        except ValueError as ve:
            context["error"] = f"Invalid input: {str(ve)}"
        except Exception as e:
            context["error"] = f"Prediction error: {str(e)}"

    return render(request, "home.html", context)