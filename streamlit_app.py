# app/streamlit_app.py
# Streamlit app for house price prediction

import sys
import os
from pathlib import Path

# --- Make sure project root and src/ are importable (fixes Streamlit working-dir issue) ---
ROOT = Path(__file__).resolve().parents[1]   # project root
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))
# -------------------------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np

# Import helper functions from src/predict.py
# src/predict.py must define: load_model() -> (preproc, model) and predict_from_dict(dict) -> price
from src.predict import load_model, predict_from_dict

st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("House Price Predictor")
st.write("A simple demo — enter features and get a predicted house price.")

# Load the pipeline once and cache it
@st.cache_data
def _load_pipeline():
    try:
        preproc, model = load_model()
        return preproc, model, None
    except Exception as e:
        return None, None, str(e)

preproc, model, load_error = _load_pipeline()

if load_error:
    st.error("Error loading model pipeline:\n\n" + load_error)
    st.stop()

# Create inputs based on common kc dataset fields
cols, inputs = st.columns([2, 1])
with cols:
    bedrooms = st.number_input("Bedrooms", value=3, min_value=0)
    bathrooms = st.number_input("Bathrooms", value=2.0, min_value=0.0, step=0.25)
    sqft_living = st.number_input("Sqft living", value=1800, min_value=100)
    sqft_lot = st.number_input("Sqft lot", value=5000, min_value=100)
    floors = st.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0], index=0)
    waterfront = st.selectbox("Waterfront (0/1)", [0, 1], index=0)
    view = st.slider("View (0-4)", 0, 4, 0)
    condition = st.slider("Condition (1-5)", 1, 5, 3)
    grade = st.slider("Grade (1-13)", 1, 13, 7)
    sqft_above = st.number_input("Sqft above", value=1200, min_value=0)
    sqft_basement = st.number_input("Sqft basement", value=600, min_value=0)
    yr_built = st.number_input("Year built", value=1985, min_value=1800, max_value=2025)
    yr_renovated = st.number_input("Year renovated (0 if none)", value=0, min_value=0)
    zipcode = st.number_input("Zipcode", value=98103)
    lat = st.number_input("Latitude", value=47.66, format="%.6f")
    long = st.number_input("Longitude", value=-122.37, format="%.6f")
    sqft_living15 = st.number_input("Sqft living (15 nearest)", value=1500, min_value=0)
    sqft_lot15 = st.number_input("Sqft lot (15 nearest)", value=5000, min_value=0)

# Build feature dict in same column order your model expects
features = {
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "sqft_living": sqft_living,
    "sqft_lot": sqft_lot,
    "floors": floors,
    "waterfront": waterfront,
    "view": view,
    "condition": condition,
    "grade": grade,
    "sqft_above": sqft_above,
    "sqft_basement": sqft_basement,
    "yr_built": yr_built,
    "yr_renovated": yr_renovated,
    "zipcode": zipcode,
    "lat": lat,
    "long": long,
    "sqft_living15": sqft_living15,
    "sqft_lot15": sqft_lot15
}

if st.button("Predict price"):
    try:
        # We use predict_from_dict which loads model internally (or relies on the cached pipeline)
        price = predict_from_dict(features)
        st.success(f"Predicted price: ${price:,.0f}")
    except Exception as e:
        st.error("Prediction error:\n\n" + str(e))

