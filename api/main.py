import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import mlflow
import mlflow.xgboost

# --- Configuration ---
# Use the service name 'mlflow' from docker-compose
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "Pump_Efficiency_Prediction"

# In-memory cache for loaded models to avoid reloading on every request
MODELS_CACHE = {}

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Pump Efficiency Prediction API",
    description="API to predict energy consumption (kWh) for water pumps.",
    version="1.0.0"
)

# --- Pydantic Models for Input Validation ---
# This model defines the structure and types for the incoming prediction request
# It should contain all the features your model was trained on.
class PumpFeatures(BaseModel):
    pump_id: str = Field(..., example="pump_1", description="Identifier of the pump (e.g., 'pump_1')")
    Flow_Rate_m3h: float = Field(..., example=595.5)
    Line_to_Line_Voltage: float = Field(..., example=410.1)
    Current_Amps: float = Field(..., example=170.2)
    Power_Factor: float = Field(..., example=0.92)
    Hour_of_Day: int = Field(..., example=10)
    Day_of_Week: int = Field(..., example=2)
    Month: int = Field(..., example=6)
    Is_Weekend: int = Field(..., example=0)
    Flow_Rate_sq: float = Field(..., example=354620.25)
    Rolling_Avg_Current: float = Field(..., example=175.0)
    Rolling_Std_Current: float = Field(..., example=0.5)
    Lag_1_Current: float = Field(..., example=174.8)
    
    class Config:
        schema_extra = {
            "example": {
                "pump_id": "pump_1",
                "Flow_Rate_m3h": 595.5,
                "Line_to_Line_Voltage": 410.1,
                "Current_Amps": 170.2,
                "Power_Factor": 0.92,
                "Hour_of_Day": 10,
                "Day_of_Week": 2,
                "Month": 6,
                "Is_Weekend": 0,
                "Flow_Rate_sq": 354620.25,
                "Rolling_Avg_Current": 175.0,
                "Rolling_Std_Current": 0.5,
                "Lag_1_Current": 174.8,
            }
        }

# --- Helper Functions ---
def get_model(pump_id: str):
    """
    Loads a model from the MLflow Model Registry.
    Uses an in-memory cache to avoid repeated loads.
    """
    if pump_id in MODELS_CACHE:
        print(f"Loading model for {pump_id} from cache.")
        return MODELS_CACHE[pump_id]

    print(f"Loading model for {pump_id} from MLflow...")
    try:
        # Find the latest run for the given pump_id
        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME],
            filter_string=f"tags.pump_id = '{pump_id}'",
            order_by=["start_time DESC"],
            max_results=1,
        )

        if runs.empty:
            raise HTTPException(status_code=404, detail=f"No model found for pump_id: {pump_id}")

        latest_run_id = runs.iloc[0]["run_id"]
        print(f"Found latest run_id: {latest_run_id} for {pump_id}")

        # Construct the model URI
        model_artifact_path = f"xgb-pump-model-{pump_id}"
        model_uri = f"runs:/{latest_run_id}/{model_artifact_path}"
        
        # Load the model
        model = mlflow.xgboost.load_model(model_uri)
        
        # Store in cache
        MODELS_CACHE[pump_id] = model
        print(f"Model for {pump_id} loaded and cached.")
        return model

    except Exception as e:
        print(f"Error loading model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model for {pump_id}. Error: {str(e)}")


# --- API Endpoints ---
@app.get("/")
def read_root():
    """Root endpoint for health check."""
    return {"message": "Pump Efficiency Prediction API is running"}

@app.post("/predict")
def predict(features: PumpFeatures):
    """
    Predicts Energy_kWh based on input features.
    """
    pump_id = features.pump_id
    model = get_model(pump_id)

    if model is None:
        raise HTTPException(status_code=404, detail=f"Model for pump_id '{pump_id}' not found.")

    # The features used for training (from your model_training.py)
    feature_cols = [
        "Flow_Rate_m3h", "Line_to_Line_Voltage", "Current_Amps", "Power_Factor",
        "Hour_of_Day", "Day_of_Week", "Month", "Is_Weekend", "Flow_Rate_sq",
        "Rolling_Avg_Current", "Rolling_Std_Current", "Lag_1_Current"
    ]
    
    # Create a DataFrame from the input, ensuring correct column order
    input_data = features.dict()
    input_df = pd.DataFrame([input_data])
    
    # Exclude pump_id from the feature set for prediction
    X_predict = input_df[feature_cols]

    try:
        # Make the prediction
        prediction = model.predict(X_predict)
        
        # The result is a numpy array, get the first element
        predicted_kwh = float(prediction[0])

        return {
            "pump_id": pump_id,
            "predicted_Energy_kWh": predicted_kwh,
            "model_info": f"Model loaded for {pump_id}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed. Error: {str(e)}")