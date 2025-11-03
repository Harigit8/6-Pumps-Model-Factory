from mlflow.tracking import MlflowClient
import mlflow.pyfunc

client = MlflowClient(tracking_uri="http://localhost:5500")

# Fetch the run IDs for each pump
pump_ids = ["pump_1", "pump_2", "pump_3", "pump_4", "pump_5", "pump_6"]
models = {}

for pump_id in pump_ids:
    # Fetch the latest run for each pump
    runs = client.search_runs(
        experiment_ids=["0"],  # Assuming your experiment ID is 0
        filter_string=f"tags.mlflow.runName LIKE '%{pump_id}%'",
        order_by=["attribute.start_time DESC"],
        max_results=1
    )

    if runs:
        run = runs[0]
        model_uri = f"runs:/{run.info.run_id}/xgb-pump-model-{pump_id}"
        model = mlflow.pyfunc.load_model(model_uri)
        models[pump_id] = model
    else:
        print(f"No runs found for {pump_id}")
