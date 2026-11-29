# Predictive Maintenance System 🚀

## 🌐 Live Demo
https://predictive-maintenance-system-rdlf.onrender.com

---

## 📌 Overview
Predictive Maintenance System is an end-to-end machine learning web application trained on the **NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)**. It predicts imminent equipment failure ($\text{RUL} \le 30$ cycles) from operational sensor telemetry and delivers real-time visual risk analytics to help industries reduce unplanned downtime and optimize maintenance scheduling.

---

## ✨ Features
- **Leakage-Free ML Pipeline:** Engine-wise train/test splitting with `RUL` excluded from input features so predictions rely strictly on physical sensor degradation (`0.9912` ROC-AUC, `98.39%` failure recall).
- **Tuned Safety Threshold:** Calibrated `30%` failure probability cutoff (`0.30`) prioritizing early fault detection.
- **Interactive Monitoring Dashboard:** Responsive Django & Tailwind CSS interface with one-click engine telemetry presets (*Healthy Engine*, *Degrading / Watch*, and *Critical Failure*).
- **Real-Time Risk Analytics:** Live Chart.js failure probability doughnut gauge and normalized sensor stress comparison charts against healthy training medians.
- **Actionable Maintenance Guidance:** Automated diagnostic recommendations tailored to normal, watch, and critical risk levels.

---

## 🛠️ Tech Stack
- **Backend:** Python, Django, Gunicorn
- **Machine Learning & Data Processing:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend & Visualization:** HTML5, Tailwind CSS, Chart.js

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/imaabhijeet/Predictive-Maintenance-System.git](https://github.com/imaabhijeet/Predictive-Maintenance-System.git)
cd Predictive-Maintenance-System
