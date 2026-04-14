from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Initialize variables
model = None
scaler = None
label_encoders = None
target_encoder = None
data = None
metrics = None

def init_app():
    """Initialize the model and data"""
    global model, scaler, label_encoders, target_encoder, data, metrics
    
    # Load data
    data = pd.read_csv("patient_data.csv")
    
    # Prepare data
    label_encoders = {}
    categorical_cols = ['smoking_status', 'family_history', 'existing_conditions']
    
    data_copy = data.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        data_copy[col] = le.fit_transform(data_copy[col])
        label_encoders[col] = le
    
    target_encoder = LabelEncoder()
    data_copy['disease_label'] = target_encoder.fit_transform(data_copy['disease_label'])
    
    X = data_copy.drop("disease_label", axis=1)
    y = data_copy["disease_label"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'X': X,
        'y': y,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'confusion_matrix': cm.tolist(),
        'classes': target_encoder.classes_.tolist()
    }

# Initialize on startup
init_app()

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/api/dashboard')
def get_dashboard():
    """Get dashboard data"""
    risk_counts = data['disease_label'].value_counts().to_dict()
    
    high_risk = risk_counts.get('HIGH', 0)
    moderate_risk = risk_counts.get('MODERATE', 0)
    low_risk = risk_counts.get('LOW', 0)
    
    return jsonify({
        'total_patients': len(data),
        'accuracy': float(metrics['accuracy']) * 100,
        'high_risk': high_risk,
        'low_risk': low_risk,
        'moderate_risk': moderate_risk,
        'high_risk_pct': (high_risk / len(data) * 100),
        'low_risk_pct': (low_risk / len(data) * 100),
        'moderate_risk_pct': (moderate_risk / len(data) * 100),
        'avg_age': float(data['age'].mean()),
        'avg_bmi': float(data['bmi'].mean()),
        'avg_glucose': float(data['glucose_level'].mean()),
        'avg_cholesterol': float(data['cholesterol'].mean())
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict patient risk"""
    try:
        req_data = request.json
        
        patient_input = {
            'age': float(req_data['age']),
            'bmi': float(req_data['bmi']),
            'smoking_status': req_data['smoking_status'],
            'family_history': req_data['family_history'],
            'blood_pressure': float(req_data['blood_pressure']),
            'glucose_level': float(req_data['glucose_level']),
            'cholesterol': float(req_data['cholesterol']),
            'existing_conditions': req_data['existing_conditions']
        }
        
        # Prepare input
        input_df = pd.DataFrame([patient_input])
        for col in label_encoders.keys():
            value = input_df[col].iloc[0]
            if value in label_encoders[col].classes_:
                input_df[col] = label_encoders[col].transform(input_df[col])
            else:
                # Handle unknown categories by assigning to default (0)
                input_df[col] = 0
        
        input_scaled = scaler.transform(input_df)
        
        # Predict
        probs = model.predict_proba(input_scaled)[0]
        pred_class = np.argmax(probs)
        risk_score = round(np.max(probs) * 100, 2)
        risk_category = target_encoder.inverse_transform([pred_class])[0]
        
        # Get risk factors
        risk_factors = []
        if patient_input['age'] > data['age'].quantile(0.75):
            risk_factors.append("Age above 75th percentile")
        if patient_input['bmi'] > data['bmi'].quantile(0.75):
            risk_factors.append("BMI elevated compared to dataset")
        if patient_input['blood_pressure'] > data['blood_pressure'].quantile(0.75):
            risk_factors.append("Blood pressure higher than recommended")
        if patient_input['glucose_level'] > data['glucose_level'].quantile(0.75):
            risk_factors.append("Glucose level elevated")
        if patient_input['cholesterol'] > data['cholesterol'].quantile(0.75):
            risk_factors.append("Cholesterol above safe levels")
        if patient_input['smoking_status'] == 'Yes':
            risk_factors.append("Active smoker")
        if patient_input['family_history'] == 'Yes':
            risk_factors.append("Family history of disease")
        
        return jsonify({
            'risk_score': risk_score,
            'risk_category': risk_category,
            'confidence': risk_score,
            'probabilities': {
                metrics['classes'][i]: float(probs[i]) * 100 
                for i in range(len(metrics['classes']))
            },
            'risk_factors': risk_factors,
            'patient_data': patient_input
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/model-analysis')
def model_analysis():
    """Get model analysis data"""
    report = classification_report(
        metrics['y_test'],
        metrics['y_pred'],
        target_names=metrics['classes'],
        output_dict=True
    )
    
    feature_importance = pd.DataFrame({
        'feature': metrics['X'].columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    return jsonify({
        'accuracy': float(metrics['accuracy']) * 100,
        'confusion_matrix': metrics['confusion_matrix'],
        'classes': metrics['classes'],
        'test_count': int(len(metrics['y_test'])),
        'feature_importance': {
            'features': feature_importance['feature'].tolist(),
            'scores': feature_importance['importance'].tolist()
        },
        'classification_report': {
            class_name: {
                'precision': float(report[class_name]['precision']),
                'recall': float(report[class_name]['recall']),
                'f1_score': float(report[class_name]['f1-score'])
            }
            for class_name in metrics['classes']
        }
    })

@app.route('/api/patients')
def get_patients():
    """Get patient database"""
    risk_filter = request.args.getlist('risk') or metrics['classes']
    age_min = request.args.get('age_min', type=int, default=18)
    age_max = request.args.get('age_max', type=int, default=100)
    bmi_min = request.args.get('bmi_min', type=float, default=15.0)
    bmi_max = request.args.get('bmi_max', type=float, default=50.0)
    
    filtered = data[
        (data['disease_label'].isin(risk_filter)) &
        (data['age'] >= age_min) &
        (data['age'] <= age_max) &
        (data['bmi'] >= bmi_min) &
        (data['bmi'] <= bmi_max)
    ]
    
    return jsonify({
        'total': len(data),
        'filtered': len(filtered),
        'patients': filtered.to_dict('records')
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')
