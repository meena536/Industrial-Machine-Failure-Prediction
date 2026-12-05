from fastapi.testclient import TestClient
import src.api as api

class DummyModel:
    def predict(self, frame):
        return [1 if frame.iloc[0]["workload"] > 80 else 0]
    def predict_proba(self, frame):
        return [[0.1, 0.9]] if frame.iloc[0]["workload"] > 80 else [[0.9, 0.1]]

def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(api, "model", DummyModel())
    client = TestClient(api.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_high_risk_prediction(monkeypatch):
    monkeypatch.setattr(api, "model", DummyModel())
    client = TestClient(api.app)
    response = client.post("/predict", json={
        "temperature": 95, "vibration": 9, "workload": 95,
        "operating_hours": 20, "maintenance_days": 90
    })
    assert response.status_code == 200
    assert response.json()["failure_risk"] == "HIGH"

def test_input_validation(monkeypatch):
    monkeypatch.setattr(api, "model", DummyModel())
    client = TestClient(api.app)
    response = client.post("/predict", json={
        "temperature": 95, "vibration": 9, "workload": 150,
        "operating_hours": 20, "maintenance_days": 90
    })
    assert response.status_code == 422
