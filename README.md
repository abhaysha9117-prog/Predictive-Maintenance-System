# Predictive Maintenance System 🚀

## 🌐 Live Demo
https://predictive-maintenance-system-rdlf.onrender.com

---

## 📌 Overview
**Predictive Maintenance System** is an end-to-end machine learning web application trained on the **NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)**. It predicts imminent equipment failure ($\text{RUL} \le 30$ cycles) from operational sensor telemetry and delivers real-time risk visualizations and maintenance recommendations to minimize unplanned industrial downtime.

---

## ✨ Features
- **Leakage-Free ML Pipeline:** Uses engine-wise train/test splitting and excludes `RUL` from training features so predictions rely strictly on physical sensor degradation.
- **High-Recall Failure Detection:** Tuned early-warning probability threshold (`30%` risk cutoff) achieving **98.39% recall** and **0.9912 ROC-AUC** on unseen test engines.
- **Calibrated Telemetry Inference:** Populates background sensors using training median baselines (`feature_medians.json`) for stable real-world predictions.
- **Interactive Analytics Dashboard:** Built with Django, Tailwind CSS, and Chart.js featuring one-click engine presets (*Healthy Engine*, *Degrading / Watch*, *Critical Failure*), a failure probability doughnut gauge, and a sensor stress comparison chart.
- **Actionable Maintenance Guidance:** Automatically maps risk tiers to clear operational inspection recommendations.

---

## 📊 Model Performance (NASA C-MAPSS FD001)
Evaluated on 20 unseen test engines (`4,070` operational cycles):

| Model | Decision Threshold | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.50 | 0.7109 | 0.9677 | 0.8197 | 0.9916 |
| **Random Forest Classifier (Deployed)** | **0.30** | 0.6394 | **0.9839** | 0.7751 | **0.9912** |

---

## 🛠️ Tech Stack
- **Backend:** Python, Django, Gunicorn
- **Machine Learning & Data:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend:** HTML5, Tailwind CSS, Chart.js

---

## ⚙️ Installation & Local Setup

### 1. Clone Repository
```bash
git clone [https://github.com/imaabhijeet/Predictive-Maintenance-System.git](https://github.com/imaabhijeet/Predictive-Maintenance-System.git)
cd Predictive-Maintenance-System
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
cd maintenance_web
python manage.py runserver
```
Open `http://127.0.0.1:8000/` in your browser.

---

## 👨‍💻 Team Members

### Team Member
- **Abhay Kumar Sharma**
- **Abhijeet Kumar Singh**

---

## 🚀 Future Improvements
- Multi-operating-condition training across NASA C-MAPSS subsets (`FD002`–`FD004`)
- Sequence deep learning models (`LSTM` / `1D-CNN`) for direct RUL estimation
- Live MQTT/REST IoT sensor ingestion with automated email/SMS maintenance alerts