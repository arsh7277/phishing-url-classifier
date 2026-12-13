import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from app.features import extract_features
import re

app = FastAPI(title="Malicious URL Classifier")

# Load the saved dictionary once, when the API starts
artifact = joblib.load("malicious_url_classifier.pkl")
model = artifact["model"]
label_encoder = artifact["label_encoder"]
feature_columns = artifact["feature_columns"]


class URLInput(BaseModel):
    url: str

def normalize_url(url: str) -> str:
    url = url.strip()
    url = re.sub(r"^https?://", "", url)
    if "/" not in url:
        url += "/"
    return url
@app.get("/")
def home():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: URLInput):
    features = extract_features(normalize_url(data.url))
    X = pd.DataFrame([features])[feature_columns]

    pred_index = model.predict(X)[0]
    label = label_encoder.inverse_transform([pred_index])[0]

    probabilities = model.predict_proba(X)[0]
    scores = {
        cls: round(float(p), 4)
        for cls, p in zip(label_encoder.classes_, probabilities)
    }

    return {"url": data.url, "prediction": label, "probabilities": scores}