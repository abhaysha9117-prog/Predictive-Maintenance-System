# Predictive Maintenance System 🚀

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-4.2%2B-092E20?logo=django&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Deployment](https://img.shields.io/badge/Render-Live%20Demo-46E3B7?logo=render&logoColor=white)

## 🌐 Live Demo
**[Launch Predictive Maintenance AI Web App](https://predictive-maintenance-system-rdlf.onrender.com)**

---

## 📌 Overview
**Predictive Maintenance System** is an end-to-end machine learning web application trained on the **NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)**. It predicts imminent equipment failure ($\text{RUL} \le 30$ cycles) from operational cycle and sensor telemetry, helping industrial maintenance teams prevent unexpected breakdowns, reduce downtime, and schedule targeted inspections.

---

## ✨ Key Features
- **Leakage-Free ML Pipeline:** Uses engine-wise train/test splitting and excludes `RUL` from training features so predictions rely strictly on physical sensor degradation patterns.
- **High-Recall Early Warning (`30%` Cutoff):** Tuned probability threshold catches **98.39%** of imminent failure cycles (610 out of 620 test failure cycles) to minimize missed breakdowns.
- **Calibrated Sensor Inference:** Maps live telemetry inputs (`cycle`, LPT Temperature `sensor_4`, HPC Static Pressure `sensor_11`, and Bypass Ratio `sensor_15`) while populating unentered channels with healthy training medians (`feature_medians.json`).
- **Interactive Analytics Dashboard:** Built with Django, Tailwind CSS, and Chart.js featuring one-click engine health presets (*Healthy*, *Degrading / Watch*, *Critical Failure*), a failure probability doughnut gauge, and a telemetry stress comparison bar chart.
- **Automated Maintenance Guidance:** Translates predicted risk tiers into clear operational inspection recommendations.

---

## 📊 Model Performance (NASA C-MAPSS FD001)
Evaluated on **20 unseen test engines (4,070 operational cycles)** after training on **80 engines (16,561 cycles)** across **21 features**:

| Model | Decision Threshold | Precision (Failure) | Recall (Failure) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.50 | 71.09% | 96.77% | 0.8197 | **0.9916** |
| **Random Forest (Production)** | **0.30** | 63.94% | **98.39%** | 0.7751 | **0.9912** |

- **Confusion Matrix (Random Forest @ 0.30 Threshold):** `3,106` True Negatives | `344` False Positives | `10` False Negatives | `610` True Positives (`91%` overall accuracy).

---

## 🛠️ Tech Stack
- **Backend:** Python, Django, Gunicorn
- **Machine Learning & Data:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend & Visualization:** HTML5, Tailwind CSS, Chart.js

---

## 📁 Project Structure
```text
Predictive-Maintenance-System/
├── data/                     # Raw and processed C-MAPSS FD001 datasets
├── maintenance_web/
│   ├── maintenance_web/      # Django project settings, URLs, and WSGI config
│   ├── predictor/            # Inference views, templates, model & median JSONs
│   └── manage.py
├── models/                   # Saved Random Forest model, feature names & medians
├── notebooks/                # Preprocessing, splitting, training & evaluation scripts
├── report/                   # Project documentation (Predictive_Maintenance_Report.docx)
├── Procfile                  # Gunicorn production server configuration for Render
├── requirements.txt          # Python dependencies
└── test_model.py             # CLI model inference test script
