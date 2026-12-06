from fastapi.testclient import TestClient

from carprice.api import create_app
from carprice.predictors import FakePredictor, extract_primary_metrics
from conftest import read_log, sample_car_payload


def test_predict_returns_price(client, predictor):
    response = client.post("/predict", json=sample_car_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "fake-car-price-predictor"
    assert body["predicted_price_sar"] == 68000.0
    assert body["was_clipped"] is False
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert predictor.calls == 1


def test_negative_prediction_is_clipped_to_minimum(settings):
    negative_predictor = FakePredictor(fixed_price=-18500.0, min_price_sar=5000.0)
    with TestClient(create_app(predictor=negative_predictor, settings=settings)) as client:
        response = client.post("/predict", json=sample_car_payload(year=1998, mileage=420000))
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price_sar"] == 5000.0
    assert body["was_clipped"] is True


def test_request_id_from_caller_is_reused(client):
    response = client.post(
        "/predict", json=sample_car_payload(), headers={"X-Request-ID": "abc-123"}
    )
    assert response.headers["X-Request-ID"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


def test_unsafe_request_id_is_replaced(client):
    response = client.post(
        "/predict", json=sample_car_payload(), headers={"X-Request-ID": "a b"}
    )
    assert response.headers["X-Request-ID"] != "a b"
    assert len(response.headers["X-Request-ID"]) == 32


def test_invalid_years_are_rejected(client, predictor):
    assert client.post("/predict", json=sample_car_payload(year=1950)).status_code == 400
    assert client.post("/predict", json=sample_car_payload(year=2030)).status_code == 400
    assert predictor.calls == 0


def test_classic_year_in_domain_is_accepted(client, predictor):
    response = client.post("/predict", json=sample_car_payload(year=1985))
    assert response.status_code == 200
    assert predictor.calls == 1


def test_invalid_mileage_is_rejected(client, predictor):
    assert client.post("/predict", json=sample_car_payload(mileage=-500)).status_code == 400
    assert client.post("/predict", json=sample_car_payload(mileage=10_000_000)).status_code == 400
    assert predictor.calls == 0


def test_invalid_engine_size_is_rejected(client, predictor):
    response = client.post("/predict", json=sample_car_payload(engine_size=25.0))
    assert response.status_code == 400
    assert predictor.calls == 0


def test_invalid_options_tier_is_rejected(client, predictor):
    response = client.post("/predict", json=sample_car_payload(options="SuperMax"))
    assert response.status_code == 400
    assert predictor.calls == 0


def test_every_request_writes_one_log_line(client, settings):
    client.post("/predict", json=sample_car_payload(), headers={"X-Request-ID": "good-1"})
    client.post(
        "/predict", json=sample_car_payload(year=1950), headers={"X-Request-ID": "bad-1"}
    )
    ok, error = read_log(settings.log_path)
    assert ok["request_id"] == "good-1" and ok["status"] == "ok"
    assert ok["predicted_price_sar"] == 68000.0
    assert ok["was_clipped"] is False
    assert ok["latency_ms"] >= 0
    assert error["request_id"] == "bad-1" and error["status"] == "error"
    assert error["error"] == "InvalidYear"


def test_notebook_nested_metadata_format_is_supported():
    nested_meta = {
        "metrics": {
            "Linear Regression": {"R2": 0.7265, "MAE": 21475.5, "RMSE": 38876.8},
            "Final Model (Clipped)": {"R2": 0.8000, "MAE": 18566.28, "RMSE": 33248.65},
        }
    }
    parsed = extract_primary_metrics(nested_meta)
    assert parsed["R2"] == 0.8000
    assert parsed["MAE"] == 18566.28
