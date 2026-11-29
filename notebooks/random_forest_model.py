import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Load train-test data
X_train = pd.read_csv("../data/processed/X_train.csv")
y_train = pd.read_csv("../data/processed/y_train.csv").values.ravel()

X_test = pd.read_csv("../data/processed/X_test.csv")
y_test = pd.read_csv("../data/processed/y_test.csv").values.ravel()

# Train Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Evaluate at tuned threshold (0.30)
y_prob = rf_model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.30).astype(int)

print("Confusion Matrix (Threshold = 0.30):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# Save artifacts to both models/ and maintenance_web/predictor/
feature_names = list(X_train.columns)
feature_medians = X_train.median().to_dict()

output_dirs = ["../models", "../maintenance_web/predictor"]
for out_dir in output_dirs:
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(rf_model, os.path.join(out_dir, "random_forest_model.pkl"))
    with open(os.path.join(out_dir, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)
    with open(os.path.join(out_dir, "feature_medians.json"), "w") as f:
        json.dump(feature_medians, f, indent=2)

print("\nSaved model, feature_names.json, and feature_medians.json successfully.")