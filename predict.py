# src/predict.py
import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join("models", "model.joblib")

def load_model():
    """
    Load and return (preprocessor, model) from models/model.joblib
    """
    preproc, model = joblib.load(MODEL_PATH)
    return preproc, model

def predict_from_dict(feature_dict):
    """
    Given a dict of features (single sample), return predicted price in dollars.
    """
    preproc, model = load_model()
    df = pd.DataFrame([feature_dict])
    X_proc = preproc.transform(df)
    log_pred = model.predict(X_proc)[0]
    price_pred = np.expm1(log_pred)   # invert log1p used during training
    return price_pred

# optional quick-run test
if __name__ == "__main__":
    sample = {
      "bedrooms": 3, "bathrooms": 2.25, "sqft_living": 1800,
      "sqft_lot": 5000, "floors": 1, "waterfront": 0, "view": 0,
      "condition": 3, "grade": 7, "sqft_above": 1200, "sqft_basement": 600,
      "yr_built": 1985, "yr_renovated": 0, "zipcode": 98103, "lat": 47.66, "long": -122.37,
      "sqft_living15": 1500, "sqft_lot15": 5000
    }
    print(predict_from_dict(sample))
