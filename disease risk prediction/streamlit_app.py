import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Disease Risk Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .high-risk {
        background-color: #ffcccc;
        border-left: 4px solid #ff0000;
    }
    .moderate-risk {
        background-color: #ffffcc;
        border-left: 4px solid #ffaa00;
    }
    .low-risk {
        background-color: #ccffcc;
        border-left: 4px solid #00aa00;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("🏥 Chronic Disease Risk Prediction System")
st.markdown("""
    **Advanced AI-Powered Health Analytics Platform**
    
    This system uses machine learning to predict the risk of chronic diseases (Diabetes, Hypertension, etc.)
    based on patient health metrics. It provides actionable insights for preventive healthcare.
""")

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None

# Load data
@st.cache_data
def load_data():
    try:
        data = pd.read_csv("patient_data.csv")
        return data
    except FileNotFoundError:
        st.error("patient_data.csv not found!")
        return None

# Train model
@st.cache_resource
def train_model(data):
    if data is None:
        return None, None, None, None, None
    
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
    
    return model, scaler, label_encoders, target_encoder, {
        'X': X,
        'y': y,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'accuracy': accuracy
    }

# Load and train model
data = load_data()
if data is not None:
    model, scaler, label_encoders, target_encoder, metrics = train_model(data)
    st.session_state.model_trained = True
else:
    st.stop()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page:",
    ["📊 Dashboard", "🔮 Predict Risk", "📈 Model Analysis", "📋 Patient Database"]
)

# ============================================================
# PAGE 1: DASHBOARD
# ============================================================
if page == "📊 Dashboard":
    st.header("System Overview & Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients Analyzed", len(data), "patients")
    
    with col2:
        st.metric("Model Accuracy", f"{metrics['accuracy']*100:.1f}%", "high precision")
    
    with col3:
        high_risk_count = (data['disease_label'] == 'HIGH').sum()
        st.metric("High Risk Cases", high_risk_count, f"{high_risk_count/len(data)*100:.1f}%")
    
    with col4:
        low_risk_count = (data['disease_label'] == 'LOW').sum()
        st.metric("Low Risk Cases", low_risk_count, f"{low_risk_count/len(data)*100:.1f}%")
    
    st.divider()
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Distribution")
        risk_counts = data['disease_label'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=risk_counts.index,
            values=risk_counts.values,
            marker=dict(colors=['#00aa00', '#ffaa00', '#ff0000'])
        )])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Average Metrics by Risk Level")
        risk_summary = data.groupby('disease_label')[['age', 'bmi', 'blood_pressure', 'glucose_level', 'cholesterol']].mean()
        fig = go.Figure()
        
        for col in risk_summary.columns:
            fig.add_trace(go.Bar(
                name=col.replace('_', ' ').title(),
                x=risk_summary.index,
                y=risk_summary[col]
            ))
        
        fig.update_layout(barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Statistical Summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Patient Demographics")
        fig = go.Figure()
        fig.add_trace(go.Box(
            y=data[data['disease_label']=='HIGH']['age'],
            name='HIGH Risk',
            marker_color='#ff0000'
        ))
        fig.add_trace(go.Box(
            y=data[data['disease_label']=='MODERATE']['age'],
            name='MODERATE Risk',
            marker_color='#ffaa00'
        ))
        fig.add_trace(go.Box(
            y=data[data['disease_label']=='LOW']['age'],
            name='LOW Risk',
            marker_color='#00aa00'
        ))
        fig.update_layout(title="Age Distribution by Risk", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("BMI vs Glucose Level")
        fig = px.scatter(
            data,
            x='bmi',
            y='glucose_level',
            color='disease_label',
            color_discrete_map={'LOW': '#00aa00', 'MODERATE': '#ffaa00', 'HIGH': '#ff0000'},
            size='age',
            hover_data=['age', 'blood_pressure', 'cholesterol']
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 2: PREDICT RISK
# ============================================================
elif page == "🔮 Predict Risk":
    st.header("Individual Patient Risk Assessment")
    
    st.markdown("""
        Enter patient health metrics below to get an instant risk prediction.
        The model analyzes multiple factors to provide a comprehensive risk assessment.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Patient Information")
        age = st.slider("Age (years)", 18, 100, 50)
        bmi = st.slider("BMI (kg/m²)", 15.0, 50.0, 27.5)
        blood_pressure = st.slider("Blood Pressure (mmHg)", 80, 200, 130)
        glucose_level = st.slider("Glucose Level (mg/dL)", 60, 300, 120)
    
    with col2:
        st.subheader("Lifestyle & Medical History")
        smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
        family_history = st.selectbox("Family History of Disease", ["No", "Yes"])
        cholesterol = st.slider("Cholesterol (mg/dL)", 100, 400, 200)
        existing_conditions = st.selectbox(
            "Existing Conditions",
            ["No", "Diabetes", "Hypertension", "Heart Disease"]
        )
    
    # Prediction button
    if st.button("🔍 Analyze Risk", key="predict", use_container_width=True):
        patient_input = {
            'age': age,
            'bmi': bmi,
            'smoking_status': smoking_status,
            'family_history': family_history,
            'blood_pressure': blood_pressure,
            'glucose_level': glucose_level,
            'cholesterol': cholesterol,
            'existing_conditions': existing_conditions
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
        
        # Display results
        st.divider()
        st.subheader("📋 Risk Assessment Results")
        
        # Risk gauge
        col1, col2, col3 = st.columns(3)
        
        with col1:
            risk_color_map = {'LOW': '#00aa00', 'MODERATE': '#ffaa00', 'HIGH': '#ff0000'}
            risk_value_map = {'LOW': 33, 'MODERATE': 66, 'HIGH': 100}
            
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=risk_score,
                title={'text': "Risk Score"},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': risk_color_map[risk_category]},
                    'steps': [
                        {'range': [0, 33], 'color': "#e0ffe0"},
                        {'range': [33, 66], 'color': "#ffffe0"},
                        {'range': [66, 100], 'color': "#ffe0e0"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.metric("Risk Category", risk_category, "prediction")
            
            # Risk explanation
            if risk_category == 'HIGH':
                st.markdown("""
                <div class="metric-card high-risk">
                    <strong>⚠️ High Risk Detected</strong><br>
                    Immediate medical consultation recommended.
                </div>
                """, unsafe_allow_html=True)
            elif risk_category == 'MODERATE':
                st.markdown("""
                <div class="metric-card moderate-risk">
                    <strong>⚡ Moderate Risk</strong><br>
                    Lifestyle modifications and regular monitoring advised.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="metric-card low-risk">
                    <strong>✅ Low Risk</strong><br>
                    Continue healthy lifestyle habits.
                </div>
                """, unsafe_allow_html=True)
        
        with col3:
            st.metric("Confidence Score", f"{risk_score}%", "model confidence")
            
            st.markdown("**Risk Probability Distribution:**")
            prob_df = pd.DataFrame({
                'Risk Level': target_encoder.classes_,
                'Probability': probs * 100
            })
            
            fig = go.Figure(data=[go.Bar(
                x=prob_df['Risk Level'],
                y=prob_df['Probability'],
                marker=dict(color=prob_df['Risk Level'].map({
                    'LOW': '#00aa00',
                    'MODERATE': '#ffaa00',
                    'HIGH': '#ff0000'
                }))
            )])
            fig.update_layout(
                title="Prediction Probability",
                xaxis_title="Risk Category",
                yaxis_title="Probability (%)",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed Analysis
        st.divider()
        st.subheader("📊 Detailed Patient Analysis")
        
        analysis_col1, analysis_col2 = st.columns(2)
        
        with analysis_col1:
            st.markdown("**Health Metrics Comparison**")
            comparison_data = pd.DataFrame({
                'Metric': ['Age', 'BMI', 'Blood Pressure', 'Glucose', 'Cholesterol'],
                'Patient Value': [age, bmi, blood_pressure, glucose_level, cholesterol],
                'Dataset Average': [
                    data['age'].mean(),
                    data['bmi'].mean(),
                    data['blood_pressure'].mean(),
                    data['glucose_level'].mean(),
                    data['cholesterol'].mean()
                ]
            })
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Patient',
                x=comparison_data['Metric'],
                y=comparison_data['Patient Value'],
                marker_color='#1f77b4'
            ))
            fig.add_trace(go.Bar(
                name='Dataset Avg',
                x=comparison_data['Metric'],
                y=comparison_data['Dataset Average'],
                marker_color='#ff7f0e'
            ))
            fig.update_layout(barmode='group', height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with analysis_col2:
            st.markdown("**Risk Factor Summary**")
            risk_factors = []
            
            if age > data['age'].quantile(0.75):
                risk_factors.append("• Age above 75th percentile")
            if bmi > data['bmi'].quantile(0.75):
                risk_factors.append("• BMI elevated compared to dataset")
            if blood_pressure > data['blood_pressure'].quantile(0.75):
                risk_factors.append("• Blood pressure higher than recommended")
            if glucose_level > data['glucose_level'].quantile(0.75):
                risk_factors.append("• Glucose level elevated")
            if cholesterol > data['cholesterol'].quantile(0.75):
                risk_factors.append("• Cholesterol above safe levels")
            if smoking_status == 'Yes':
                risk_factors.append("• Active smoker")
            if family_history == 'Yes':
                risk_factors.append("• Family history of disease")
            
            if risk_factors:
                st.write("**Identified Risk Factors:**")
                for factor in risk_factors:
                    st.write(factor)
            else:
                st.write("✅ **No major risk factors identified**")
        
        # Recommendations
        st.divider()
        st.subheader("💊 Recommendations")
        
        rec_col1, rec_col2 = st.columns(2)
        
        with rec_col1:
            st.markdown("**Immediate Actions:**")
            if risk_category == 'HIGH':
                st.write("""
                - Schedule appointment with primary care physician
                - Get comprehensive blood work done
                - Consider specialist referral
                - Monitor vital signs daily
                """)
            elif risk_category == 'MODERATE':
                st.write("""
                - Schedule regular check-ups every 3-6 months
                - Make lifestyle modifications
                - Increase physical activity
                - Review diet and nutrition
                """)
            else:
                st.write("""
                - Maintain current lifestyle
                - Annual health screening
                - Continue regular exercise
                - Keep healthy diet
                """)
        
        with rec_col2:
            st.markdown("**Long-term Prevention:**")
            st.write("""
            - Exercise: 150 min/week moderate activity
            - Diet: Mediterranean or DASH diet
            - Weight Management: Maintain healthy BMI
            - Stress Management: Meditation/yoga
            - Sleep: 7-9 hours per night
            - No Smoking: Quit if current smoker
            - Alcohol: Moderate consumption
            """)

# ============================================================
# PAGE 3: MODEL ANALYSIS
# ============================================================
elif page == "📈 Model Analysis":
    st.header("Machine Learning Model Performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Accuracy", f"{metrics['accuracy']*100:.1f}%")
    
    with col2:
        st.metric("Total Samples", len(metrics['y_test']))
    
    with col3:
        st.metric("Test Set Size", f"{len(metrics['y_test'])/len(data)*100:.1f}%")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(metrics['y_test'], metrics['y_pred'])
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=target_encoder.classes_,
            y=target_encoder.classes_,
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 12}
        ))
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Classification Report")
        report = classification_report(metrics['y_test'], metrics['y_pred'], 
                                      target_names=target_encoder.classes_,
                                      output_dict=True)
        
        report_df = pd.DataFrame(report).transpose()
        report_df = report_df[['precision', 'recall', 'f1-score']]
        
        fig = go.Figure(data=[
            go.Bar(name='Precision', x=report_df.index, y=report_df['precision']),
            go.Bar(name='Recall', x=report_df.index, y=report_df['recall']),
            go.Bar(name='F1-Score', x=report_df.index, y=report_df['f1-score'])
        ])
        fig.update_layout(
            title="Model Metrics by Risk Class",
            barmode='group',
            height=400,
            xaxis_title="Risk Category",
            yaxis_title="Score"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    st.subheader("Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': metrics['X'].columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    fig = go.Figure(data=[go.Bar(
        y=feature_importance['Feature'],
        x=feature_importance['Importance'],
        orientation='h',
        marker_color='#1f77b4'
    )])
    fig.update_layout(
        title="Feature Importance in Risk Prediction",
        xaxis_title="Importance Score",
        yaxis_title="Features",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown(f"""
    **Model Information:**
    - Algorithm: Random Forest Classifier
    - Number of Trees: 100
    - Test Accuracy: {metrics['accuracy']*100:.2f}%
    - Total Features: {len(metrics['X'].columns)}
    """)

# ============================================================
# PAGE 4: PATIENT DATABASE
# ============================================================
elif page == "📋 Patient Database":
    st.header("Patient Database & Analytics")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        risk_filter = st.multiselect(
            "Filter by Risk Level",
            ["LOW", "MODERATE", "HIGH"],
            default=["LOW", "MODERATE", "HIGH"]
        )
    
    with col2:
        age_range = st.slider("Age Range", 18, 100, (18, 100))
    
    with col3:
        bmi_range = st.slider("BMI Range", 15.0, 50.0, (15.0, 50.0))
    
    # Apply filters
    filtered_data = data[
        (data['disease_label'].isin(risk_filter)) &
        (data['age'] >= age_range[0]) &
        (data['age'] <= age_range[1]) &
        (data['bmi'] >= bmi_range[0]) &
        (data['bmi'] <= bmi_range[1])
    ]
    
    st.subheader(f"Displaying {len(filtered_data)} of {len(data)} Patients")
    
    # Display table
    st.dataframe(
        filtered_data.style.format({
            'age': '{:.0f}',
            'bmi': '{:.2f}',
            'blood_pressure': '{:.0f}',
            'glucose_level': '{:.0f}',
            'cholesterol': '{:.0f}'
        }).background_gradient(
            subset=['disease_label'],
            cmap=pd.DataFrame(
                {'LOW': '#00aa00', 'MODERATE': '#ffaa00', 'HIGH': '#ff0000'},
                index=['color']
            )
        ),
        use_container_width=True,
        height=400
    )
    
    # Download option
    csv = filtered_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_patients.csv",
        mime="text/csv"
    )
    
    st.divider()
    
    # Statistics
    st.subheader("Statistical Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Descriptive Statistics**")
        stats = filtered_data[['age', 'bmi', 'blood_pressure', 'glucose_level', 'cholesterol']].describe()
        st.dataframe(stats)
    
    with col2:
        st.markdown("**Risk Distribution**")
        risk_dist = filtered_data['disease_label'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=risk_dist.index,
            values=risk_dist.values,
            marker=dict(colors=['#00aa00', '#ffaa00', '#ff0000'])
        )])
        st.plotly_chart(fig, use_container_width=True)

st.sidebar.divider()
st.sidebar.markdown("""
    ---
    **About This System**
    
    This AI-powered health analytics platform helps predict chronic disease risk based on patient health metrics.
    
    **Disclaimer:** This system is for informational purposes only and should not replace professional medical advice.
    Always consult with healthcare professionals for medical decisions.
""")
