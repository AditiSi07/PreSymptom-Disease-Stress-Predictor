# Pre-Symptom Disease Stress Predictor

## Overview
An AI-powered crop disease risk prediction system that uses
real-time weather data and machine learning to predict
disease stress before visible symptoms appear.

## Features
- Real-time weather integration using OpenWeather API
- Crop-specific risk prediction
- Disease risk classification (Low/Medium/High)
- Preventive recommendations
- Streamlit web interface
- Random Forest based prediction model

## Tech Stack
- Python
- Streamlit
- Scikit-Learn
- Pandas
- NumPy
- OpenWeather API

## Installation

1. Clone repository

git clone <repo-link>

2. Install dependencies

pip install -r requirements.txt

3. Create appi.env

OPENWEATHER_API_KEY=your_api_key

4. Run

streamlit run app.py

## Project Workflow

User Input → Weather API → Feature Processing →
ML Model → Risk Prediction → Recommendations

## Future Improvements
- DenseNet121 integration
- CNN + BiGRU hybrid model
- Sensor fusion
- Real-world dataset training

## Authors
Aditi Singh and Team
