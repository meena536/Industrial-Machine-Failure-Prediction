from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.pipeline import add_features, FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "latest_model.joblib"

app = FastAPI(
    title="Industrial Machine Failure Prediction API",
    description="Predicts next-shift machine failure risk as HIGH or NORMAL.",
    version="1.0.0"
)

class MachineInput(BaseModel):
    temperature: float = Field(ge=0, le=200)
    vibration: float = Field(ge=0, le=20)
    workload: float = Field(ge=0, le=100)
    operating_hours: float = Field(ge=0, le=24)
    maintenance_days: float = Field(ge=0, le=1000)

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Model file is missing. Run `python -m src.pipeline` first."
        )
    return joblib.load(MODEL_PATH)

model = load_model()

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(machine: MachineInput):
    row = pd.DataFrame([machine.model_dump()])
    row = add_features(row)
    prediction = int(model.predict(row[FEATURES])[0])
    probability = float(model.predict_proba(row[FEATURES])[0][1])
    return {
        "failure_risk": "HIGH" if prediction == 1 else "NORMAL",
        "failure_probability": round(probability, 4)
    }
