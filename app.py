# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("rf_pipeline.joblib")

FEATURES = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]

@app.route("/", methods=["GET"])
def home():
    return "Disease prediction API is running. POST JSON to /predict"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    row = {f: float(data.get(f, 0)) for f in FEATURES}
    X = pd.DataFrame([row])
    proba = float(model.predict_proba(X)[0,1])
    pred = int(proba >= 0.5)
    return jsonify({"probability": proba, "prediction": pred, "used_features": row})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
