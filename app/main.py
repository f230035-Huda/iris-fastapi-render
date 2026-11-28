from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
# Initialize FastAPI
app = FastAPI(
    title="Iris Flower Prediction API",
    description="Predict Iris flower species using Machine Learning",
    version="1.0"
)
# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.joblib"
model = joblib.load(MODEL_PATH)
# Class names
class_names = ["setosa", "versicolor", "virginica"]
# Input data validation
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Iris Flower Prediction API is running"
    }
# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }
# Prediction endpoint
@app.post("/predict")
def predict(data: IrisInput):

    input_data = pd.DataFrame([{
        "sepal length (cm)": data.sepal_length,
        "sepal width (cm)": data.sepal_width,
        "petal length (cm)": data.petal_length,
        "petal width (cm)": data.petal_width
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_class": int(prediction),
        "predicted_species": class_names[prediction]
    }
