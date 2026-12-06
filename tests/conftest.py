import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from carprice.api import create_app
from carprice.config import Settings
from carprice.predictors import FakePredictor


def sample_car_payload(**overrides) -> dict:
    payload = {
        "make": "Toyota",
        "car_type": "Camry",
        "year": 2019,
        "origin": "Saudi",
        "color": "White",
        "options": "Full",
        "engine_size": 2.5,
        "fuel_type": "Gas",
        "gear_type": "Automatic",
        "mileage": 75000,
        "region": "Riyadh",
    }
    payload.update(overrides)
    return payload


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def settings(tmp_path):
    return Settings(log_path=tmp_path / "requests.jsonl")


@pytest.fixture
def predictor():
    return FakePredictor(fixed_price=68000.0)


@pytest.fixture
def client(predictor, settings):
    with TestClient(create_app(predictor=predictor, settings=settings)) as test_client:
        yield test_client
