"""Unit tests for FastAPI backend endpoints using TestClient."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "data_available" in body


def test_overview_and_stats_endpoints():
    for path in ("/overview", "/emails/stats", "/employees/top", "/temporal/monthly", "/temporal/yearly", "/temporal/hourly", "/network/summary", "/network/top", "/nlp/keywords", "/nlp/topics", "/nlp/topic-distribution", "/anomalies"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed on {path}: {resp.text}"


def test_employee_not_found_returns_404():
    resp = client.get("/employees/nonexistent_user_xyz@enron.com")
    assert resp.status_code == 404


def test_predict_validation_error():
    resp = client.post("/anomalies/predict", json={"email_count": -5})
    assert resp.status_code == 422
