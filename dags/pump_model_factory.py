from airflow import DAG
from airflow.operators.bash_operator import BashOperator
from datetime import datetime

# Define the list of pump IDs
pump_ids = ["pump_1", "pump_2", "pump_3", "pump_4", "pump_5", "pump_6"]

dag = DAG(
    'pump_model_factory',
    schedule_interval=None,
    start_date=datetime(2025, 1, 1),
    catchup=False
)

for pump_id in pump_ids:
    train_task = BashOperator(
        task_id=f'train_{pump_id}',
        bash_command=f'python /opt/airflow/dags/model_training.py --config /opt/airflow/dags/params.yaml --pump_id {pump_id}',
        dag=dag,
    )
