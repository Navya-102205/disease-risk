# ==========================================================
# Chronic Disease Risk Prediction System
# Predicts LOW / MODERATE / HIGH Risk for Chronic Disease
# Example: Diabetes / Hypertension Risk Classification
# ==========================================================

# Install required libraries first:
# pip install pandas numpy scikit-learn shap matplotlib joblib

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================================
# STEP 1: Load Dataset
# ==========================================================
# Example CSV columns:
# age, bmi, smoking_status, family_history, blood_pressure,
# glucose_level, cholesterol, existing_conditions, disease_label

data = pd.read_csv("patient_data.csv")

print("Dataset Preview:")
print(data.head())

# ==========================================================
# STEP 2: Encode Categorical Variables
# ==========================================================

label_encoders = {}

categorical_cols = ['smoking_status', 'family_history', 'existing_conditions']

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Encode target labels
target_encoder = LabelEncoder()
data['disease_label'] = target_encoder.fit_transform(data['disease_label'])

# ==========================================================
# STEP 3: Split Features and Labels
# ==========================================================

X = data.drop("disease_label", axis=1)
y = data["disease_label"]

# ==========================================================
# STEP 4: Normalize Numerical Features
# ==========================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# STEP 5: Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==========================================================
# STEP 6: Train Classification Model
# ==========================================================

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ==========================================================
# STEP 7: Evaluate Model
# ==========================================================

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================================
# STEP 8: Risk Prediction Function
# ==========================================================

def predict_patient_risk(patient_input):
    """
    patient_input = dictionary containing patient features
    Example:
    {
        'age': 45,
        'bmi': 31.2,
        'smoking_status': 'Yes',
        'family_history': 'Yes',
        'blood_pressure': 140,
        'glucose_level': 180,
        'cholesterol': 220,
        'existing_conditions': 'Hypertension'
    }
    """

    input_df = pd.DataFrame([patient_input])

    # Encode categorical columns
    for col in categorical_cols:
        value = input_df[col].iloc[0]
        if value in label_encoders[col].classes_:
            input_df[col] = label_encoders[col].transform(input_df[col])
        else:
            input_df[col] = 0

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict probabilities
    probs = model.predict_proba(input_scaled)[0]
    pred_class = np.argmax(probs)

    risk_score = round(np.max(probs) * 100, 2)
    risk_category = target_encoder.inverse_transform([pred_class])[0]

    return risk_score, risk_category, input_scaled

# ==========================================================
# STEP 9: Feature Importance Explanation using SHAP
# ==========================================================

explainer = shap.TreeExplainer(model)

def explain_prediction(input_scaled):
    shap_values = explainer.shap_values(input_scaled)

    print("\nTop Contributing Features:")
    shap.summary_plot(shap_values, input_scaled, feature_names=X.columns)

# ==========================================================
# STEP 10: Example Prediction
# ==========================================================

new_patient = {
    'age': 52,
    'bmi': 29.5,
    'smoking_status': 'Yes',
    'family_history': 'Yes',
    'blood_pressure': 150,
    'glucose_level': 190,
    'cholesterol': 240,
    'existing_conditions': 'Diabetes'
}

score, category, scaled_input = predict_patient_risk(new_patient)

print("\n===================================")
print("Predicted Risk Score:", score)
print("Predicted Risk Category:", category)
print("===================================")

# Show explanation
explain_prediction(scaled_input)

# ==========================================================
# STEP 11: Save Model
# ==========================================================

joblib.dump(model, "chronic_disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved successfully!")