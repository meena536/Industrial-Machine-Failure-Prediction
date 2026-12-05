# Practical Report: Industrial Machine Failure Prediction

## 1. Aim
To build an MLOps workflow that predicts whether an industrial machine has HIGH or NORMAL failure risk during the next operating shift.

## 2. Problem statement
Machine failure risk is influenced by temperature, vibration, workload, operating hours and maintenance history. Increased production targets may increase workload and stress. The system trains a baseline model and an updated model after adding stress-condition records.

## 3. Dataset and versioning
- V1 contains 300 synthetic normal-workload records.
- V2 contains all V1 records plus 120 additional synthetic high-workload records.
- A common held-out test set is selected from V1 before training. Both models are evaluated on this same test set to make the comparison fair.
- Dataset CSV files are generated in the `data` directory.

## 4. Preprocessing and feature engineering
A reusable function creates:
1. Temperature-vibration index.
2. Maintenance-overdue indicator.

The same function is called during model training and API prediction.

## 5. Model development
Random Forest Classifier is used.
- Baseline: trained using V1 training records.
- Updated model: trained using V1 training records and the additional V2 stress records.

## 6. Evaluation
The models are compared using:
- Precision
- Recall
- F1-score for the positive class (HIGH risk)
- Confusion matrix

Copy the actual results from `reports/metrics.json` after running the pipeline.

## 7. MLflow
MLflow records separate runs for the baseline and updated models and registers both under `IndustrialMachineFailureRisk`. The registered model versions can be viewed in the MLflow UI.

## 8. Prefect
A Prefect flow runs the pipeline for preprocessing, training, evaluation and registration.

## 9. CI/CD using GitHub Actions
The workflow in `.github/workflows/ci.yml` installs dependencies, executes the pipeline and runs automated tests. Tests cover dataset sizes, engineered features, API prediction and invalid input rejection.

## 10. FastAPI deployment
- `/health` checks service status.
- `/predict` accepts machine sensor/maintenance values and returns HIGH or NORMAL with a predicted probability.

## 11. Result
The pipeline generates V1 and V2 datasets, trains and evaluates both models, logs/registers them in MLflow, saves the updated model for serving, and exposes prediction through FastAPI. Record the actual metric values and attach screenshots after execution.

## 12. Conclusion
The project demonstrates dataset versioning, reusable feature engineering, model comparison, experiment tracking, model registration, workflow automation, CI testing and API-based model serving.
