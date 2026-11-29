# Predictive Maintenance System 🚀

## 🌐 Live Demo
https://predictive-maintenance-system-rdlf.onrender.com

---

## 📌 Overview
Predictive Maintenance System is an end-to-end machine learning web application trained on the NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001). It predicts imminent equipment failure (`RUL ≤ 30` cycles) from operational telemetry and provides real-time risk analytics to minimize unplanned industrial downtime.

---

## ✨ Features
- Leakage-free Random Forest classification with engine-wise train/test splitting
- Tuned early-warning failure threshold (`30%` risk cutoff) prioritizing high recall
- Interactive Django & Tailwind CSS dashboard with one-click engine health presets
- Real-time Chart.js failure probability gauge and sensor stress comparison charts
- Automated maintenance action recommendations

---

## 🛠️ Tech Stack
- **Backend:** Python, Django, Gunicorn
- **Machine Learning:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend:** HTML5, Tailwind CSS, Chart.js

---

## ⚙️ Installation & Local Setup

### 1. Clone Repository
```bash
git clone [https://github.com/imaabhijeet/Predictive-Maintenance-System.git](https://github.com/imaabhijeet/Predictive-Maintenance-System.git)
cd Predictive-Maintenance-System