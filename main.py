# main.py - Consolidated AgriNova Prototype
# This single file contains the entire application: Streamlit frontend, Flask backend, ML models, utils, services, and routes.
# To run:
# - Backend (Flask): python main.py --backend
# - Frontend (Streamlit): python main.py --frontend
# Ensure requirements.txt is installed: pip install -r requirements.txt

import argparse
import json
import logging
import re
import sqlite3
import sys
from io import BytesIO

import requests
from flask import Blueprint, Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
import streamlit as st

# Configure logging
logging.basicConfig(level=logging.INFO)

# Utils (helpers.py)
def validate_crop_inputs(data):
    """Validate inputs for crop recommendation."""
    errors = []
    if not (0 <= data.get('soil_ph', 0) <= 14):
        errors.append("Soil pH must be between 0 and 14.")
    if not (0 <= data.get('soil_moisture', 0) <= 100):
        errors.append("Soil moisture must be between 0 and 100.")
    if not (-50 <= data.get('temperature', 0) <= 50):
        errors.append("Temperature must be between -50 and 50°C.")
    if not (0 <= data.get('humidity', 0) <= 100):
        errors.append("Humidity must be between 0 and 100%.")
    if not (0 <= data.get('rainfall', 0)):
        errors.append("Rainfall must be non-negative.")
    if data.get('region') and not re.match(r'^[a-zA-Z\s]+$', data['region']):
        errors.append("Region must contain only letters and spaces.")
    return errors

def validate_image(file):
    """Basic image validation."""
    if not file or not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        return "Invalid file type. Upload a PNG or JPG image."
    return None

# Models (crop_model.py and disease_model.py)
def predict_crop(soil_ph, soil_moisture, temperature, humidity, rainfall, region=None):
    """Simulate crop prediction based on inputs."""
    # Simple rule-based logic (hardcoded for demo)
    if soil_ph > 7 and temperature > 20:
        recommended = "Rice"
        alternatives = ["Wheat", "Corn"]
        yield_est = "High (5-7 tons/ha)"
        water_req = "High (1200-1500 mm/year)"
        tips = "Ensure flooded fields; use nitrogen-rich fertilizers."
    elif soil_moisture > 50 and rainfall > 500:
        recommended = "Sugarcane"
        alternatives = ["Cotton", "Soybean"]
        yield_est = "Medium (60-80 tons/ha)"
        water_req = "Medium (1000-1200 mm/year)"
        tips = "Irrigate during dry spells; monitor for pests."
    else:
        recommended = "Maize"
        alternatives = ["Barley", "Potato"]
        yield_est = "Medium (4-6 tons/ha)"
        water_req = "Medium (500-800 mm/year)"
        tips = "Plant in rows; rotate crops annually."
    
    return {
        "recommended_crop": recommended,
        "alternatives": alternatives,
        "yield_estimate": yield_est,
        "water_requirement": water_req,
        "tips": tips
    }

def detect_disease(image_file):
    """Simulate disease detection from image."""
    # For demo, always return the same result (ignore image content)
    return {
        "disease": "Leaf Blight",
        "confidence": 0.92,
        "treatment": "Apply fungicide like copper sulfate; remove infected leaves.",
        "fertilizer": "Use balanced NPK fertilizer with micronutrients.",
        "prevention": "Ensure proper spacing; avoid overhead watering."
    }

# Services (services.py)
def log_prediction(module, inputs, result):
    """Log predictions to SQLite."""
    conn = sqlite3.connect('predictions.db')
    conn.execute('''CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY,
        module TEXT,
        inputs TEXT,
        result TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.execute('INSERT INTO logs (module, inputs, result) VALUES (?, ?, ?)',
                 (module, str(inputs), str(result)))
    conn.commit()
    conn.close()

def get_crop_recommendation(data):
    """Service for crop prediction."""
    result = predict_crop(**data)
    log_prediction("crop", data, result)
    return result

def get_disease_detection(image_file):
    """Service for disease detection."""
    result = detect_disease(image_file)
    log_prediction("disease", {"image": image_file.filename}, result)
    return result

# Routes (routes.py)
api = Blueprint('api', __name__)

@api.route('/predict-crop', methods=['POST'])
def predict_crop_route():
    data = request.get_json()
    errors = validate_crop_inputs(data)
    if errors:
        return jsonify({"error": errors}), 400
    try:
        result = get_crop_recommendation(data)
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error in crop prediction: {e}")
        return jsonify({"error": "Internal server error"}), 500

@api.route('/detect-disease', methods=['POST'])
def detect_disease_route():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files['image']
    error = validate_image(file)
    if error:
        return jsonify({"error": error}), 400
    try:
        result = get_disease_detection(file)
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error in disease detection: {e}")
        return jsonify({"error": "Internal server error"}), 500

# Backend App (backend/app.py)
def create_flask_app():
    app = Flask(__name__)
    CORS(app)  # Enable CORS for Streamlit integration
    app.register_blueprint(api, url_prefix='/api')
    return app

# Frontend App (frontend/app.py)
def run_streamlit_app():
    # Custom CSS for agricultural theme
    st.markdown("""
    <style>
        .main { background-color: #f0f8e7; }
        .stButton>button { background-color: #4CAF50; color: white; }
        .stTabs [data-baseweb="tab-list"] { background-color: #8BC34A; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🌱 AgriNova: AI-Powered Agriculture Platform")

    # Session state for history
    if 'history' not in st.session_state:
        st.session_state.history = []

    tab1, tab2 = st.tabs(["Crop Recommendation", "Disease Detection"])

    # Crop Recommendation Tab
    with tab1:
        st.header("Recommend a Crop")
        with st.form("crop_form"):
            soil_ph = st.slider("Soil pH", 0.0, 14.0, 7.0)
            soil_moisture = st.slider("Soil Moisture (%)", 0, 100, 50)
            temperature = st.number_input("Temperature (°C)", -50, 50, 25)
            humidity = st.slider("Humidity (%)", 0, 100, 60)
            rainfall = st.number_input("Rainfall (mm/year)", 0, 10000, 1000)
            region = st.text_input("Region (optional)", "")
            submitted = st.form_submit_button("Get Recommendation")
        
        if submitted:
            data = {
                "soil_ph": soil_ph,
                "soil_moisture": soil_moisture,
                "temperature": temperature,
                "humidity": humidity,
                "rainfall": rainfall,
                "region": region
            }
            with st.spinner("Predicting..."):
                try:
                    response = requests.post("http://localhost:5000/api/predict-crop", json=data)
                    if response.status_code == 200:
                        result = response.json()
                        st.success("Recommendation ready!")
                        st.subheader(f"Recommended Crop: {result['recommended_crop']}")
                        st.write(f"Alternatives: {', '.join(result['alternatives'])}")
                        st.write(f"Yield Estimate: {result['yield_estimate']}")
                        st.write(f"Water Requirement: {result['water_requirement']}")
                        st.write(f"Tips: {result['tips']}")
                        st.session_state.history.append({"type": "crop", "result": result})
                    else:
                        st.error(f"Error: {response.json().get('error', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Failed to connect to API: {e}")

    # Disease Detection Tab
    with tab2:
        st.header("Detect Plant Disease")
        uploaded_file = st.file_uploader("Upload Plant Image", type=["png", "jpg", "jpeg"])
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            if st.button("Detect Disease"):
                with st.spinner("Analyzing..."):
                    try:
                        files = {"image": uploaded_file.getvalue()}
                        response = requests.post("http://localhost:5000/api/detect-disease", files=files)
                        if response.status_code == 200:
                            result = response.json()
                            st.success("Detection complete!")
                            st.subheader(f"Disease: {result['disease']}")
                            st.write(f"Confidence: {result['confidence'] * 100:.1f}%")
                            st.write(f"Treatment: {result['treatment']}")
                            st.write(f"Fertilizer: {result['fertilizer']}")
                            st.write(f"Prevention: {result['prevention']}")
                            st.session_state.history.append({"type": "disease", "result": result})
                        else:
                            st.error(f"Error: {response.json().get('error', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Failed to connect to API: {e}")

    # History Section
    st.header("Prediction History")
    if st.session_state.history:
        for i, entry in enumerate(st.session_state.history):
            st.write(f"{i+1}. {entry['type'].title()}: {entry['result']}")
    else:
        st.write("No predictions yet.")

# Main execution
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run AgriNova Prototype")
    parser.add_argument('--backend', action='store_true', help='Run Flask backend')
    parser.add_argument('--frontend', action='store_true', help='Run Streamlit frontend')
    args = parser.parse_args()

    if args.backend:
        app = create_flask_app()
        app.run(debug=True, host='0.0.0.0', port=5000)
    elif args.frontend:
        run_streamlit_app()
    else:
        print("Usage: python main.py --backend or python main.py --frontend")
        sys.exit(1)