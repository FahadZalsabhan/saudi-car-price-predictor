"""The core of the product: car features in, validated SAR price out, one log line.

The HTTP API and the web UI are two front doors to this same core, so the
validation, minimum-price clipping (>= 5,000 SAR), and logging rules exist
in exactly one place.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from carprice.config import Settings
from carprice.logs import JsonlLogger
from carprice.predictors import Predictor
from carprice.schemas import CarFeatures, PredictionResult

VALID_OPTIONS = {"Standard", "Semi Full", "Full"}
VALID_FUEL_TYPES = {"Gas", "Diesel", "Hybrid"}
VALID_GEAR_TYPES = {"Automatic", "Manual"}


class InputError(Exception):
    """The client sent something we refuse to process."""


class InvalidYear(InputError):
    pass


class InvalidMileage(InputError):
    pass


class InvalidEngineSize(InputError):
    pass


class InvalidCategory(InputError):
    pass


def validate_car_features(features: CarFeatures, settings: Settings) -> CarFeatures:
    """Validate untrusted car inputs against the dataset domain, or raise InputError."""
    if not (settings.min_year <= features.year <= settings.max_year):
        raise InvalidYear(
            f"Year {features.year} is out of range ({settings.min_year}-{settings.max_year})."
        )
    if not (0 <= features.mileage <= settings.max_mileage):
        raise InvalidMileage(
            f"Mileage {features.mileage:,} km must be between 0 and {settings.max_mileage:,} km."
        )
    if not (settings.min_engine_size <= features.engine_size <= settings.max_engine_size):
        raise InvalidEngineSize(
            f"Engine size {features.engine_size}L must be between "
            f"{settings.min_engine_size}L and {settings.max_engine_size}L."
        )
    if features.options not in VALID_OPTIONS:
        raise InvalidCategory(
            f"Options '{features.options}' is invalid; choose one of {sorted(VALID_OPTIONS)}."
        )
    if features.fuel_type not in VALID_FUEL_TYPES:
        raise InvalidCategory(
            f"Fuel type '{features.fuel_type}' is invalid; choose one of {sorted(VALID_FUEL_TYPES)}."
        )
    if features.gear_type not in VALID_GEAR_TYPES:
        raise InvalidCategory(
            f"Gear type '{features.gear_type}' is invalid; choose one of {sorted(VALID_GEAR_TYPES)}."
        )
    return features


class PredictionService:
    def __init__(
        self, predictor: Predictor, settings: Settings, logger: JsonlLogger
    ) -> None:
        self.predictor = predictor
        self.settings = settings
        self.logger = logger

    def predict(self, features: CarFeatures, request_id: str) -> PredictionResult:
        started = time.perf_counter()
        record: dict[str, object] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "model_id": self.predictor.model_id,
            "make": features.make,
            "car_type": features.car_type,
            "year": features.year,
            "mileage": features.mileage,
            "region": features.region,
        }
        try:
            validated = validate_car_features(features, self.settings)
            raw_price = float(self.predictor.predict_raw(validated))
        except Exception as exc:
            record.update(
                status="error",
                error=type(exc).__name__,
                latency_ms=_elapsed_ms(started),
            )
            self.logger.write(record)
            raise

        min_price = float(self.predictor.min_price_sar)
        was_clipped = raw_price < min_price
        price = round(max(min_price, raw_price), 2)
        latency_ms = _elapsed_ms(started)

        record.update(
            status="ok",
            error=None,
            latency_ms=latency_ms,
            predicted_price_sar=price,
            was_clipped=was_clipped,
        )
        self.logger.write(record)

        return PredictionResult(
            request_id=request_id,
            model_id=self.predictor.model_id,
            predicted_price_sar=price,
            was_clipped=was_clipped,
            latency_ms=latency_ms,
            input_features=validated,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
