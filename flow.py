from prefect import flow, task
from src.pipeline import run_pipeline

@task(name="preprocess-train-evaluate-register")
def execute_mlops_pipeline():
    return run_pipeline()

@flow(name="industrial-machine-failure-mlops")
def machine_failure_flow():
    """Prefect workflow for preprocessing, training, evaluation and registration."""
    return execute_mlops_pipeline()

if __name__ == "__main__":
    machine_failure_flow()
