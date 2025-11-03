import os
import argparse
import yaml
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.xgboost
from mlflow.models import infer_signature

def train_model(config_path: str, pump_id: str):
    print(f"Training model for pump: {pump_id}")
    print(f"Looking for config at: {os.path.abspath(config_path)}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("--- Loading Data and Params ---")
    data_path = "/opt/airflow/data/processed/featured_pump_data.csv"
    print(f"Looking for data at: {data_path}")

    featured_df = pd.read_csv(data_path, parse_dates=['Timestamp']).sort_values(by='Timestamp')

    print(f"Total records in data: {len(featured_df)}")
    print(f"Unique Pump_IDs in data: {featured_df['Pump_ID'].unique()}")

    pump_id_int = int(pump_id.split('_')[1])
    featured_df = featured_df[featured_df['Pump_ID'] == pump_id_int]

    print(f"Records for pump {pump_id}: {len(featured_df)}")

    if len(featured_df) == 0:
        print(f"No records found for pump {pump_id}. Skipping training.")
        return None

    data_split_config = config['data_split']
    model_params_config = config['model_params']['xgboost']
    cv_config = config.get('cross_validation', {'n_splits': 5})

    features_to_exclude = ['Timestamp', 'Pump_ID', 'Energy_kWh', 'kWh_per_m3', 'Flow_per_Amp']
    feature_cols = [c for c in featured_df.columns if c not in features_to_exclude]
    target_col = 'Energy_kWh'

    X = featured_df[feature_cols]
    y = featured_df[target_col]

    print(f"Number of samples: {len(X)}")

    if len(X) == 0:
        print(f"No samples for pump {pump_id}. Skipping training.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, **data_split_config)

    print("--- Starting MLflow Experiment ---")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("Pump_Efficiency_Prediction")

    # End all active runs
    while mlflow.active_run():
        mlflow.end_run()

    # Use a unique run name
    with mlflow.start_run(run_name=f"pump_{pump_id}_run_{datetime.now().isoformat()}") as run:
        mlflow.log_params(model_params_config)
        mlflow.log_params(data_split_config)
        mlflow.log_params(cv_config)
        mlflow.set_tag("pump_id", pump_id)

        # Cross-validation
        tscv = TimeSeriesSplit(n_splits=cv_config['n_splits'])
        model_cv = xgb.XGBRegressor(**model_params_config)
        cv_scores = cross_val_score(
            model_cv, X_train, y_train, cv=tscv, scoring='neg_root_mean_squared_error'
        )
        mlflow.log_metric("mean_cv_rmse", -cv_scores.mean())
        mlflow.log_metric("std_cv_rmse", cv_scores.std())
        print(f"CV RMSE: {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Final training
        model = xgb.XGBRegressor(**model_params_config)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        # Evaluate
        y_pred = model.predict(X_test)
        metrics = {
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'r2': float(r2_score(y_test, y_pred))
        }
        mlflow.log_metrics(metrics)
        print(f"Test metrics: {metrics}")

        # Input example
        input_example = pd.DataFrame([{
            "Flow_Rate_m3h": 595.5,
            "Line_to_Line_Voltage": 410.1,
            "Current_Amps": 170.2,
            "Power_Factor": 0.92,
            "Hour_of_Day": 10,
            "Day_of_Week": 2,
            "Month": 6,
            "Is_Weekend": 0,
            "Flow_Rate_sq": 276150.25,
            "Rolling_Avg_Current": 175.0,
            "Rolling_Std_Current": 0.5,
            "Lag_1_Current": 174.8
        }])
        input_example = input_example.reindex(columns=feature_cols)
        signature = infer_signature(X_train.head(5), model.predict(X_train.head(5)))

        # Log model to MLflow without registering it
        mlflow.xgboost.log_model(
            model,
            artifact_path=f"xgb-pump-model-{pump_id}",
            signature=signature,
            input_example=input_example
        )

        # Save local pickle
        os.makedirs("models", exist_ok=True)
        with open(f"models/xgb_pump_model_{pump_id}.pkl", "wb") as f:
            pickle.dump(model, f)

        print(f"Model saved as models/xgb_pump_model_{pump_id}.pkl")
        print(f"Model logged to MLflow with run ID: {run.info.run_id}")

        return run.info.run_id

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/opt/airflow/dags/params.yaml")
    parser.add_argument("--pump_id", required=True, help="ID of the pump to train the model for")
    args = parser.parse_args()
    train_model(config_path=args.config, pump_id=args.pump_id)
