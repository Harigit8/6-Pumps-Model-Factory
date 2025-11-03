import os
import mlflow
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
from mlflow.tracking import MlflowClient

app = FastAPI(title="Pump Energy Predictor")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

models_cache: Dict[str, mlflow.pyfunc.PyFuncModel] = {}

class PumpFeatures(BaseModel):
    pump_id: str
    Flow_Rate_m3h: float
    Line_to_Line_Voltage: float
    Current_Amps: float
    Power_Factor: float
    Hour_of_Day: int
    Day_of_Week: int
    Month: int
    Is_Weekend: int
    Flow_Rate_sq: float
    Rolling_Avg_Current: float
    Rolling_Std_Current: float
    Lag_1_Current: float

class BatchRequest(BaseModel):
    records: List[PumpFeatures]

def load_model(pump_id: str) -> mlflow.pyfunc.PyFuncModel:
    """Load model for a specific pump_id."""
    if pump_id in models_cache:
        return models_cache[pump_id]

    runs = client.search_runs(
        experiment_ids=["0"],
        filter_string=f"tags.mlflow.runName LIKE '%{pump_id}%'",
        order_by=["attribute.start_time DESC"],
        max_results=1
    )

    if not runs:
        raise HTTPException(status_code=404, detail=f"No runs found for {pump_id}")

    run = runs[0]
    model_uri = f"runs:/{run.info.run_id}/xgb-pump-model-{pump_id}"
    model = mlflow.pyfunc.load_model(model_uri)
    models_cache[pump_id] = model
    return model

@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    pump_ids = ["pump_1", "pump_2", "pump_3", "pump_4", "pump_5", "pump_6"]
    for pump_id in pump_ids:
        try:
            load_model(pump_id)
        except Exception as e:
            print(f"Failed to load model for {pump_id}: {e}")

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "models_loaded": list(models_cache.keys())}

@app.post("/predict")
def predict(req: BatchRequest):
    """Prediction endpoint."""
    try:
        results = []
        for record in req.records:
            pump_id = record.pump_id
            if pump_id not in models_cache:
                raise HTTPException(status_code=404, detail=f"No model found for pump {pump_id}")

            model = models_cache[pump_id]
            df = pd.DataFrame([record.dict(exclude={'pump_id'})])
            pred = model.predict(df)[0]
            results.append({"pump_id": pump_id, "prediction": float(pred)})
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
