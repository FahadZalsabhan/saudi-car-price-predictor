"""Predictors: one interface, a fake for tests and our locally trained joblib model."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Protocol

import joblib
import pandas as pd

from carprice.schemas import CarFeatures

DEFAULT_OPTIONS: dict[str, object] = {
    "makes": [
        "Toyota",
        "Hyundai",
        "Ford",
        "Nissan",
        "Chevrolet",
        "Kia",
        "GMC",
        "Lexus",
        "Mercedes",
        "Honda",
    ],
    "make_to_types": {
        "Toyota": ["Camry", "Corolla", "Land Cruiser", "Prado", "Yaris", "Hilux"],
        "Hyundai": ["Elantra", "Sonata", "Accent", "Tucson", "Santa Fe"],
        "Ford": ["Taurus", "Explorer", "Expedition", "Crown Victoria"],
        "Nissan": ["Patrol", "Sunny", "Altima", "Maxima"],
        "Chevrolet": ["Tahoe", "Impala", "Malibu", "Suburban"],
        "Kia": ["Optima", "Cerato", "Sportage", "Rio"],
        "GMC": ["Yukon", "Sierra", "Acadia"],
        "Lexus": ["ES", "LX", "RX", "IS"],
        "Mercedes": ["E", "S", "C", "CLA"],
        "Honda": ["Accord", "Civic", "CR-V"],
    },
    "origins": ["Saudi", "Gulf Arabic", "Other", "Unknown"],
    "colors": ["White", "Black", "Silver", "Grey", "Red", "Blue", "Bronze", "Navy"],
    "car_options": ["Standard", "Semi Full", "Full"],
    "fuel_types": ["Gas", "Diesel", "Hybrid"],
    "gear_types": ["Automatic", "Manual"],
    "regions": [
        "Riyadh",
        "Jeddah",
        "Dammam",
        "Makkah",
        "Al-Medina",
        "Qassim",
        "Al-Ahsa",
        "Abha",
    ],
}


def extract_primary_metrics(metadata: dict[str, object]) -> dict[str, float]:
    """Read summary metrics from either train.py or notebook-exported model_metadata.json."""
    metrics = metadata.get("metrics", {})
    if not isinstance(metrics, dict):
        return {}
    if "R2" in metrics and isinstance(metrics["R2"], (int, float)):
        return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    for key in ("Final Model (Clipped)", "Polynomial Regression", "Linear Regression"):
        sub = metrics.get(key)
        if isinstance(sub, dict) and "R2" in sub:
            return {k: float(v) for k, v in sub.items() if isinstance(v, (int, float))}
    return {}


def load_model_metadata(
    metadata_path: Path | None, brand_models_path: Path | None = None
) -> dict[str, object]:
    """Load model_metadata.json and merge brand_models.json if present."""
    metadata: dict[str, object] = {}
    if metadata_path is not None and Path(metadata_path).exists():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))

    options = dict(DEFAULT_OPTIONS)
    raw_options = metadata.get("options")
    if isinstance(raw_options, dict):
        options.update(raw_options)

    if brand_models_path is not None and Path(brand_models_path).exists():
        brand_models = json.loads(Path(brand_models_path).read_text(encoding="utf-8"))
        if isinstance(brand_models, dict) and brand_models:
            options["make_to_types"] = brand_models
            options["makes"] = sorted(brand_models.keys())

    metadata["options"] = options
    return metadata


class Predictor(Protocol):
    """Anything that can predict a car's price in SAR from CarFeatures."""

    model_id: str
    mae_sar: float
    min_price_sar: float
    metadata: dict[str, object]

    def predict_raw(self, features: CarFeatures) -> float: ...

    def predict(self, features: CarFeatures) -> float: ...


class FakePredictor:
    """Returns a deterministic price instantly. No joblib file, no ML weights."""

    model_id = "fake-car-price-predictor"
    mae_sar = 5000.0

    def __init__(self, fixed_price: float = 68000.0, min_price_sar: float = 5000.0) -> None:
        self.fixed_price = fixed_price
        self.min_price_sar = min_price_sar
        self.calls = 0
        self.metadata: dict[str, object] = {
            "model_id": self.model_id,
            "model_name": "FakePredictor",
            "polynomial_degree": 2,
            "minimum_price": min_price_sar,
            "metrics": {"R2": 0.99, "RMSE": 6000.0, "MAE": self.mae_sar},
            "options": DEFAULT_OPTIONS,
        }

    def predict_raw(self, features: CarFeatures) -> float:
        self.calls += 1
        return float(self.fixed_price)

    def predict(self, features: CarFeatures) -> float:
        return round(max(self.min_price_sar, self.predict_raw(features)), 2)


class SklearnPredictor:
    """Loads our locally trained Polynomial Regression pipeline via joblib."""

    def __init__(
        self,
        model_path: Path,
        metadata_path: Path | None = None,
        brand_models_path: Path | None = None,
        min_price_sar: float = 5000.0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise RuntimeError(
                f"Trained model file not found at {self.model_path}. "
                "Run `uv run python train.py` (or export from car_price_model.ipynb) first."
            )

        self.pipeline = joblib.load(self.model_path)
        self.metadata = load_model_metadata(metadata_path, brand_models_path)

        degree = self.metadata.get("polynomial_degree", 2)
        default_id = f"saudi-used-cars-polynomial-deg{degree}-v1"
        self.model_id = str(self.metadata.get("model_id", default_id))

        meta_min = self.metadata.get("minimum_price")
        self.min_price_sar = (
            float(meta_min) if isinstance(meta_min, (int, float)) else float(min_price_sar)
        )

        primary_metrics = extract_primary_metrics(self.metadata)
        self.mae_sar = float(primary_metrics.get("MAE", 18566.28))
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Run one dummy prediction at startup so the first user request is instant."""
        sample = CarFeatures(
            make="Toyota",
            car_type="Camry",
            year=2019,
            origin="Saudi",
            color="White",
            options="Full",
            engine_size=2.5,
            fuel_type="Gas",
            gear_type="Automatic",
            mileage=65000,
            region="Riyadh",
        )
        self.predict(sample)

    def predict_raw(self, features: CarFeatures) -> float:
        row = pd.DataFrame(
            [
                {
                    "Make": features.make,
                    "Type": features.car_type,
                    "Year": features.year,
                    "Origin": features.origin,
                    "Color": features.color,
                    "Options": features.options,
                    "Engine_Size": features.engine_size,
                    "Fuel_Type": features.fuel_type,
                    "Gear_Type": features.gear_type,
                    "Mileage": features.mileage,
                    "Region": features.region,
                }
            ]
        )
        with self._lock:
            return round(float(self.pipeline.predict(row)[0]), 2)

    def predict(self, features: CarFeatures) -> float:
        """Predict price in SAR clipped to the minimum floor (5,000 SAR)."""
        raw_pred = self.predict_raw(features)
        return round(max(self.min_price_sar, raw_pred), 2)
