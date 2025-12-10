# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop or []
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        return X.drop(columns=self.cols_to_drop, errors='ignore')

def build_preprocessor(drop_date_id=True):
    # Adjust drop list depending on your csv columns (id, date are present in kc_house_data)
    drop_cols = ['id']
    if drop_date_id:
        drop_cols.append('date')
    preprocessor = Pipeline([
        ('drop', DropColumnsTransformer(cols_to_drop=drop_cols)),
        ('scaler', StandardScaler())
    ])
    return preprocessor
