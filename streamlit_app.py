"""
Cancer Detection using KNN - Streamlit Web Application
This Streamlit app provides a web interface for cancer detection predictions.
Deployment-ready for Streamlit Cloud.
"""

import streamlit as st
import joblib
import numpy as np
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Cancer Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 5px;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Model paths
@st.cache_resource
def load_model():
    """Load the trained model, scaler, and feature names with caching."""
    base_path = Path(__file__).parent
    
    # Try different path configurations for deployment
    possible_model_paths = [
        base_path / 'cancer_detection' / 'models' / 'knn_model.pkl',  # From root
        base_path / 'models' / 'knn_model.pkl',  # Direct models folder
        Path('cancer_detection/models/knn_model.pkl'),  # Absolute from root
        Path('cancer_detection/cancer_detection/models/knn_model.pkl'),  # Nested structure
    ]
    
    possible_scaler_paths = [
        base_path / 'cancer_detection' / 'models' / 'scaler.pkl',
        base_path / 'models' / 'scaler.pkl',
        Path('cancer_detection/models/scaler.pkl'),
        Path('cancer_detection/cancer_detection/models/scaler.pkl'),
    ]
    
    possible_feature_paths = [
        base_path / 'cancer_detection' / 'models' / 'feature_names.pkl',
        base_path / 'models' / 'feature_names.pkl',
        Path('cancer_detection/models/feature_names.pkl'),
        Path('cancer_detection/cancer_detection/models/feature_names.pkl'),
    ]
    
    model_path = None
    scaler_path = None
    feature_path = None
    
    for path in possible_model_paths:
        if path.exists():
            model_path = path
            break
    
    for path in possible_scaler_paths:
        if path.exists():
            scaler_path = path
            break
    
    for path in possible_feature_paths:
        if path.exists():
            feature_path = path
            break
    
    if model_path and scaler_path and feature_path:
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            feature_names = joblib.load(feature_path)
            return model, scaler, feature_names, None
        except Exception as e:
            return None, None, None, str(e)
    else:
        return None, None, None, "Model files not found. Please ensure models are trained."

# Load model
model, scaler, feature_names, error = load_model()

# Main header
st.markdown("""
<div class="main-header">
    <h1>🔬 Cancer Detection System</h1>
    <p>Using K-Nearest Neighbors (KNN) Machine Learning Algorithm</p>
</div>
""", unsafe_allow_html=True)

# Sidebar with information
with st.sidebar:
    st.header("📋 Information")
    st.info("""
    This system uses K-Nearest Neighbors (KNN) machine learning algorithm 
    to predict cancer based on liver function test results and patient demographics.
    
    **Note:** This is a demonstration system. For actual medical diagnosis, 
    please consult with healthcare professionals.
    """)
    
    if error:
        st.error(f"⚠️ {error}")
    elif model is not None:
        st.success("✅ Model loaded successfully!")

# Main content
if model is None or scaler is None or feature_names is None:
    st.error("""
    ⚠️ **Model Not Found**
    
    Please train the model first by running:
    ```bash
    python train_model.py
    ```
    
    Make sure the model files are located in `cancer_detection/models/` directory:
    - `knn_model.pkl`
    - `scaler.pkl`
    - `feature_names.pkl`
    """)
    st.stop()

# Create form for input
st.header("📝 Patient Information")
st.markdown("Please enter the patient's information and test results:")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50, step=1)
    gender = st.selectbox("Gender", options=["Female", "Male"], format_func=lambda x: x)
    total_bilirubin = st.number_input("Total Bilirubin (mg/dL)", min_value=0.0, value=1.0, step=0.01, format="%.2f")
    direct_bilirubin = st.number_input("Direct Bilirubin (mg/dL)", min_value=0.0, value=0.5, step=0.01, format="%.2f")
    alkaline_phosphotase = st.number_input("Alkaline Phosphotase (U/L)", min_value=0, value=100, step=1)

with col2:
    alamine_aminotransferase = st.number_input("Alamine Aminotransferase (U/L)", min_value=0, value=50, step=1)
    aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase (U/L)", min_value=0, value=50, step=1)
    total_proteins = st.number_input("Total Proteins (g/dL)", min_value=0.0, value=7.0, step=0.01, format="%.2f")
    albumin = st.number_input("Albumin (g/dL)", min_value=0.0, value=4.0, step=0.01, format="%.2f")
    albumin_globulin_ratio = st.number_input("Albumin and Globulin Ratio", min_value=0.0, value=1.0, step=0.01, format="%.2f")

# Convert gender to numeric
gender_value = 1 if gender == "Male" else 0

# Prediction button
st.markdown("---")
predict_button = st.button("🔍 Predict Cancer Risk", type="primary", use_container_width=True)

if predict_button:
    try:
        # Prepare features in the correct order
        feature_dict = {
            'Age': age,
            'Gender': gender_value,
            'Total_Bilirubin': total_bilirubin,
            'Direct_Bilirubin': direct_bilirubin,
            'Alkaline_Phosphotase': alkaline_phosphotase,
            'Alamine_Aminotransferase': alamine_aminotransferase,
            'Aspartate_Aminotransferase': aspartate_aminotransferase,
            'Total_Proteins': total_proteins,
            'Albumin': albumin,
            'Albumin_and_Globulin_Ratio': albumin_globulin_ratio
        }
        
        # Create feature array in correct order
        features = []
        for feature_name in feature_names:
            features.append(float(feature_dict.get(feature_name, 0)))
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Get confidence (probability of predicted class)
        confidence = prediction_proba[prediction] * 100
        
        # Display results
        st.markdown("---")
        st.header("🎯 Prediction Results")
        
        # Create columns for results
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            if prediction == 1:
                st.error(f"""
                ## ⚠️ Cancer Detected
                
                **Confidence:** {confidence:.2f}%
                
                The model indicates a potential risk of cancer.
                Please consult with a healthcare professional for further evaluation.
                """)
            else:
                st.success(f"""
                ## ✅ No Cancer Detected
                
                **Confidence:** {confidence:.2f}%
                
                The model indicates no signs of cancer based on the provided test results.
                """)
        
        with result_col2:
            st.subheader("📊 Probability Breakdown")
            
            no_cancer_prob = round(prediction_proba[0] * 100, 2)
            cancer_prob = round(prediction_proba[1] * 100, 2)
            
            # Display probabilities
            st.metric("No Cancer Probability", f"{no_cancer_prob}%")
            st.metric("Cancer Probability", f"{cancer_prob}%")
            
            # Progress bars
            st.progress(no_cancer_prob / 100, text=f"No Cancer: {no_cancer_prob}%")
            st.progress(cancer_prob / 100, text=f"Cancer: {cancer_prob}%")
        
        # Display input summary
        with st.expander("📋 View Input Summary"):
            st.json(feature_dict)
    
    except Exception as e:
        st.error(f"❌ An error occurred during prediction: {str(e)}")
        st.exception(e)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 1rem;'>
    <p>🔬 Cancer Detection System | Powered by KNN Machine Learning</p>
    <p><small>For demonstration purposes only. Not a substitute for professional medical advice.</small></p>
</div>
""", unsafe_allow_html=True)

