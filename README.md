# Industrial Machine Failure Prediction – MLOps

## Aim
Predict next-shift industrial machine failure risk as **HIGH** or **NORMAL** using sensor, workload and maintenance information.

## Dataset versioning
- **V1:** 300 synthetic records representing normal workload.
- **V2:** V1 plus 120 additional high-workload/stress records.
- The common held-out test set is reserved from V1 before training. Both models are evaluated on exactly the same test records.

The datasets are generated reproducibly and saved as `data/machine_data_v1.csv` and `data/machine_data_v2.csv` when the pipeline runs.

## Feature engineering
The same reusable `add_features()` function is used during training and API inference:
1. `temp_vibration_index = temperature × vibration / 100`
2. `maintenance_overdue = 1` when maintenance is more than 60 days old, otherwise `0`.

## Model and evaluation
Two Random Forest models are trained:
- Baseline model trained on V1 training records.
- Updated model trained on V1 training records plus the V2 stress records.

Both are compared on the same held-out V1 test set using positive-class Precision, Recall, F1-score and confusion matrix. The positive-class F1-score is the primary comparison metric. See `reports/metrics.json` after running the pipeline.

## MLflow model tracking and registry
Each model is logged as a separate MLflow run and registered under `IndustrialMachineFailureRisk`. The baseline and updated model are registered as separate model versions.

## Prefect workflow
`src/flow.py` defines a Prefect flow that calls the full preprocessing, training, evaluation and registration pipeline.

## GitHub Actions
`.github/workflows/ci.yml` installs dependencies, executes the pipeline, and runs tests for feature engineering, prediction endpoints and invalid input validation.

## FastAPI serving
The API exposes:
- `GET /health`
- `POST /predict`

## Run locally

Use Python 3.11 or later.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

Run the MLOps pipeline (generates datasets, trains/evaluates both models, logs and registers them in MLflow):
```bash
python -m src.pipeline
```

Run the Prefect workflow:
```bash
python -m src.flow
```

View MLflow:
```bash
mlflow ui
```
Open the local address printed by MLflow (normally `http://127.0.0.1:5000`).

Start the API in a separate terminal:
```bash
uvicorn src.api:app --reload
```

Health check:
```bash
curl http://127.0.0.1:8000/health
```

High-workload prediction:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"temperature\":95,\"vibration\":9,\"workload\":95,\"operating_hours\":20,\"maintenance_days\":90}"
```

Normal-workload prediction:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"temperature\":55,\"vibration\":2,\"workload\":45,\"operating_hours\":8,\"maintenance_days\":10}"
```

Run automated tests:
```bash
pytest -q
```

## Important note
The records are synthetic educational data, not real factory measurements. The label-generation rule is documented in `src/pipeline.py`. This project demonstrates an MLOps workflow and is not a safety-certified industrial monitoring system.
