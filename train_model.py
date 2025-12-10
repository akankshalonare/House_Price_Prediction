# src/train_model.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from preprocess import build_preprocessor

DATA_PATH = os.path.join('data', 'kc_house_data.csv')
MODEL_PATH = os.path.join('models', 'model.joblib')

def load_data(path=DATA_PATH):
    return pd.read_csv(path)

def prepare(X):
    preproc = build_preprocessor()
    X_proc = preproc.fit_transform(X)
    return preproc, X_proc

def main():
    df = load_data()
    # target and features
    y = df['price'].apply(lambda v: np.log1p(v))  # log-transform to stabilize variance
    X = df.drop(columns=['price'])
    preproc, X_proc = prepare(X)
    X_train, X_test, y_train, y_test = train_test_split(X_proc, y, test_size=0.2, random_state=42)

    # Train models
    gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
    lr = LinearRegression()

    gb.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    # Evaluate
    for name, model in [('GradientBoost', gb), ('LinearRegression', lr)]:
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name} --> MSE: {mse:.4f}, RMSE: {mse**0.5:.4f}, R2: {r2:.4f}")

    # Save pipeline: we save a tuple (preprocessor, model)
    os.makedirs('models', exist_ok=True)
    joblib.dump((preproc, gb), MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    import numpy as np
    main()
