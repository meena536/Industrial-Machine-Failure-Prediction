from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CONFIG = json.loads((ROOT / "config.json").read_text())

FEATURES = [
    "temperature", "vibration", "workload",
    "operating_hours", "maintenance_days",
    "temp_vibration_index", "maintenance_overdue"
]

def make_records(n, stress=False, seed=42):
    """Create reproducible synthetic sensor and maintenance records."""
    rng = np.random.default_rng(seed)
    if stress:
        workload = rng.integers(70, 101, n)
        temperature = rng.integers(65, 101, n)
        vibration = rng.uniform(4.0, 10.0, n)
    else:
        workload = rng.integers(35, 76, n)
        temperature = rng.integers(45, 91, n)
        vibration = rng.uniform(1.0, 9.0, n)

    df = pd.DataFrame({
        "temperature": temperature,
        "vibration": np.round(vibration, 2),
        "workload": workload,
        "operating_hours": rng.integers(1, 25, n),
        "maintenance_days": rng.integers(1, 101, n)
    })

    # A transparent synthetic label rule for this educational experiment.
    risk = (
        (df["temperature"] >= 82) |
        (df["vibration"] >= 7.8) |
        (df["workload"] >= 88) |
        ((df["workload"] >= 72) & (df["maintenance_days"] >= 75))
    )
    df["failure_risk"] = risk.astype(int)
    return df

def add_features(df):
    """Reusable feature engineering for both training and inference."""
    result = df.copy()
    result["temp_vibration_index"] = (
        result["temperature"] * result["vibration"] / 100.0
    )
    result["maintenance_overdue"] = (
        result["maintenance_days"] > 60
    ).astype(int)
    return result

def evaluate(model, x_test, y_test):
    pred = model.predict(x_test)
    return {
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

def log_and_register(model, x_train, model_name, run_name):
    mlflow.set_experiment("Industrial-Machine-Failure-Prediction")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model", "RandomForestClassifier")
        mlflow.log_param("training_records", len(x_train))
        mlflow.log_param("features", ",".join(FEATURES))
        signature = infer_signature(x_train, model.predict(x_train))
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
            signature=signature,
            input_example=x_train.head(3)
        )

def run_pipeline():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    seed = CONFIG["random_state"]
    v1 = make_records(CONFIG["v1_normal_records"], False, seed)
    stress = make_records(
        CONFIG["v2_additional_stress_records"], True, seed + 1
    )
    v2 = pd.concat([v1, stress], ignore_index=True)

    # Save explicit dataset versions.
    v1.to_csv(DATA_DIR / "machine_data_v1.csv", index=False)
    v2.to_csv(DATA_DIR / "machine_data_v2.csv", index=False)

    # Reserve the same V1 test records before either model is trained.
    train_idx, test_idx = train_test_split(
        np.arange(len(v1)),
        test_size=CONFIG["test_size"],
        random_state=seed,
        stratify=v1["failure_risk"]
    )
    v1_train = v1.iloc[train_idx].reset_index(drop=True)
    common_test = v1.iloc[test_idx].reset_index(drop=True)

    # V2 training adds only the new stress records; common test stays untouched.
    v2_train = pd.concat([v1_train, stress], ignore_index=True)

    train1 = add_features(v1_train)
    train2 = add_features(v2_train)
    test = add_features(common_test)

    x1, y1 = train1[FEATURES], train1["failure_risk"]
    x2, y2 = train2[FEATURES], train2["failure_risk"]
    x_test, y_test = test[FEATURES], test["failure_risk"]

    def create_model():
        return RandomForestClassifier(
            n_estimators=CONFIG["model_estimators"],
            random_state=seed,
            class_weight="balanced"
        )

    model_v1 = create_model()
    model_v1.fit(x1, y1)
    metrics_v1 = evaluate(model_v1, x_test, y_test)
    log_and_register(
        model_v1, x1, CONFIG["registered_model_name"], "baseline-v1"
    )

    model_v2 = create_model()
    model_v2.fit(x2, y2)
    metrics_v2 = evaluate(model_v2, x_test, y_test)
    log_and_register(
        model_v2, x2, CONFIG["registered_model_name"], "updated-v2"
    )

    joblib.dump(model_v1, MODEL_DIR / "baseline_v1.joblib")
    joblib.dump(model_v2, MODEL_DIR / "latest_model.joblib")

    report = {
        "test_records": len(common_test),
        "v1_training_records": len(v1_train),
        "v2_training_records": len(v2_train),
        "v1_metrics": metrics_v1,
        "v2_metrics": metrics_v2,
        "primary_metric": "positive-class F1 score"
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Registered both models in MLflow.")
    print("Saved serving model to models/latest_model.joblib")
    return report

if __name__ == "__main__":
    run_pipeline()
