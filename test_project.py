import pandas as pd
from src.pipeline import make_records, add_features, FEATURES

def test_v1_and_v2_record_requirements():
    v1 = make_records(300, stress=False, seed=42)
    extra = make_records(120, stress=True, seed=43)
    v2 = pd.concat([v1, extra], ignore_index=True)
    assert len(v1) >= 250
    assert len(extra) >= 100
    assert len(v2) == len(v1) + len(extra)

def test_feature_engineering_creates_two_features():
    sample = make_records(5, seed=7)
    result = add_features(sample)
    assert "temp_vibration_index" in result.columns
    assert "maintenance_overdue" in result.columns
    assert all(feature in result.columns for feature in FEATURES)

def test_feature_values_are_consistent():
    sample = pd.DataFrame([{
        "temperature": 80, "vibration": 5.0, "workload": 60,
        "operating_hours": 10, "maintenance_days": 70,
        "failure_risk": 0
    }])
    result = add_features(sample)
    assert result.loc[0, "temp_vibration_index"] == 40
    assert result.loc[0, "maintenance_overdue"] == 1
