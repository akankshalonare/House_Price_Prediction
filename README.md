🏠 House Price Predictor (Python + Streamlit + Scikit-Learn)

A machine learning–based House Price Prediction application built using Python, Pandas, Scikit-Learn, and Streamlit.
The app allows users to enter house features and instantly get a predicted selling price using a trained ML model.


🔧 Features
✔ Predict House Prices

Enter house attributes (bedrooms, bathrooms, sqft, location, etc.) and get a predicted price instantly.

✔ Preprocessing Pipeline

Automatically handles:

Removing unnecessary columns (id, date)

Scaling numerical features

Log-transforming price to improve accuracy

✔ Trained ML Model

Uses Gradient Boosting Regressor trained on the King County House Sales Dataset.

✔ Interactive Web App

Streamlit-based UI for real-time predictions.
Easy to use, no coding required.

✔ Saved Model

Model is stored in models/model.joblib and loaded automatically inside the app.


📂 Project Structure
house_price_prediction/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── kc_house_data.csv
│
├── models/
│   └── model.joblib
│
├── notebooks/
│   └── housesales.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
│
├── requirements.txt
└── README.md


📊 Model Training
✔ Algorithm Used

GradientBoostingRegressor

✔ Performance
| Metric | Score      |
| ------ | ---------- |
| RMSE   | ~0.17      |
| R²     | ~0.87–0.89 |


✔ Steps Performed
Loaded dataset
Applied log-transform to target variable
Built preprocessing pipeline
Trained and evaluated model
Saved trained model using Joblib


▶️ Running the Application
1️⃣ Install dependencies
pip install -r requirements.txt


2️⃣ Train the model (optional)
python src/train_model.py


3️⃣ Launch the Streamlit app
streamlit run app/streamlit_app.py


The app opens at:
http://localhost:8501


🗂 Technologies Used
| Component            | Technology          |
| -------------------- | ------------------- |
| Programming Language | Python              |
| Data Handling        | Pandas, NumPy       |
| Model Training       | Scikit-Learn        |
| Model Saving         | Joblib              |
| Web App              | Streamlit           |
| Visualization        | Matplotlib, Seaborn |
| Notebook Analysis    | Jupyter Notebook    |



📸 Example Output
Predicted price: $564,352


🚀 Future Enhancements
Add XGBoost / Random Forest models
Add hyperparameter tuning
Deploy online (Streamlit Cloud / Render)
Add feature importance visualization
Improve UI styling


📜 Data Source
King County (USA) House Sales dataset – includes houses sold between 2014–2015.


📘 Learning Outcomes
Implementing full ML workflow
Feature engineering & scaling
Model evaluation
Streamlit app deployment
Modular ML project structure (src/ architecture)


Author
Akanksha Lonare (akankshalonare30@gmail.com)