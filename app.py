"""
House Price Predictor - Streamlit Web Application
Author: Lalitaditya Tickoo
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1E88E5;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def load_model():
    if not os.path.exists("models/model.joblib"):
        st.error("Model not found! Please run python src/train.py first.")
        st.stop()
    model = joblib.load("models/model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    return model, scaler, feature_names


def main():
    st.markdown('<div class="main-header">🏠 House Price Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predict house prices using Machine Learning</div>', unsafe_allow_html=True)
    st.divider()
    
    model, scaler, feature_names = load_model()
    
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This app predicts house prices based on various features using 
        an ensemble ML model trained on the California Housing dataset.
        
        **Author:** Lalitaditya Tickoo
        """)
        st.divider()
        st.header("Model Performance")
        metrics = joblib.load("models/metrics.joblib") if os.path.exists("models/metrics.joblib") else None
        if metrics:
            st.metric("R2 Score", f"{metrics['r2']:.4f}")
            st.metric("MAE", f"${metrics['mae']:,.0f}")
            st.metric("RMSE", f"${metrics['rmse']:,.0f}")
    
    st.header("Enter House Details")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        med_income = st.slider("Median Income (in $10k)", min_value=0.5, max_value=15.0, value=3.5, step=0.1)
        house_age = st.slider("House Age (years)", min_value=1, max_value=52, value=25, step=1)
        avg_rooms = st.slider("Average Rooms", min_value=1.0, max_value=15.0, value=5.0, step=0.1)
    
    with col2:
        avg_bedrooms = st.slider("Average Bedrooms", min_value=0.5, max_value=5.0, value=1.0, step=0.1)
        population = st.slider("Block Population", min_value=3, max_value=35000, value=1500, step=100)
        avg_occupancy = st.slider("Average Occupancy", min_value=1.0, max_value=10.0, value=3.0, step=0.1)
    
    with col3:
        latitude = st.slider("Latitude", min_value=32.0, max_value=42.0, value=37.0, step=0.1)
        longitude = st.slider("Longitude", min_value=-125.0, max_value=-114.0, value=-120.0, step=0.1)
    
    st.divider()
    
    if st.button("Predict House Price", use_container_width=True):
        input_data = pd.DataFrame([[
            med_income, house_age, avg_rooms, avg_bedrooms,
            population, avg_occupancy, latitude, longitude
        ]], columns=feature_names)
        
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        
        st.markdown(f"""
        <div class="prediction-box">
            <div style="font-size: 1.2rem;">Estimated House Price</div>
            <div class="prediction-value">${prediction:,.0f}</div>
            <div style="font-size: 0.9rem; opacity: 0.8;">Based on the California Housing Dataset</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Input Summary")
        summary_col1, summary_col2 = st.columns(2)
        with summary_col1:
            st.markdown(f"""
            <div class="metric-card">
                <strong>Income:</strong> ${med_income * 10000:,.0f}/year<br>
                <strong>House Age:</strong> {house_age} years<br>
                <strong>Avg Rooms:</strong> {avg_rooms}<br>
                <strong>Avg Bedrooms:</strong> {avg_bedrooms}
            </div>
            """, unsafe_allow_html=True)
        with summary_col2:
            st.markdown(f"""
            <div class="metric-card">
                <strong>Population:</strong> {population:,}<br>
                <strong>Avg Occupancy:</strong> {avg_occupancy}<br>
                <strong>Location:</strong> ({latitude:.1f}, {longitude:.1f})
            </div>
            """, unsafe_allow_html=True)
    
    st.divider()
    st.markdown("<p style='text-align: center; color: #888;'>Built by Lalitaditya Tickoo | 2026</p>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()