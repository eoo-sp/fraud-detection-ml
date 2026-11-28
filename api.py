import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

bundle = joblib.load("real_fraud_model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]
columns = bundle["columns"]

app = FastAPI(title="Fraudchecker")

class Txn(BaseModel):
  features: dict[str,float]
@app.get("/")
def home():
  return{ "status": "running"}

@app.post("/check")
def check(t:Txn):
    row = pd.DataFrame([[t.features[c] for c in columns]], columns=columns)
    prob = float(model.predict_proba(row)[0][1])
    return{
        "fraud_probability": round(prob, 3),
        "alert": prob >= threshold,
        
    }
