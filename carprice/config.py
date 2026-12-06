"""Service settings, read once from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from carprice import MODELS_DIR, PROJECT_ROOT


def _env(name: str, default: str) -> str:
    return os.environ.get(f"CARPRICE_{name}", default)


@dataclass(frozen=True)
class Settings:
    model_path: Path = field(
        default_factory=lambda: Path(
            _env("MODEL_PATH", str(MODELS_DIR / "car_price_model.joblib"))
        )
    )
    metadata_path: Path = field(
        default_factory=lambda: Path(
            _env("METADATA_PATH", str(MODELS_DIR / "model_metadata.json"))
        )
    )
    brand_models_path: Path = field(
        default_factory=lambda: Path(
            _env("BRAND_MODELS_PATH", str(MODELS_DIR / "brand_models.json"))
        )
    )
    log_path: Path = field(
        default_factory=lambda: Path(
            _env("LOG_PATH", str(PROJECT_ROOT / "logs" / "requests.jsonl"))
        )
    )
    # Match the cleaned dataset domain from car_price_model.ipynb to prevent
    # unstable quadratic extrapolation on out-of-range inputs (e.g. 10M km).
    min_year: int = field(default_factory=lambda: int(_env("MIN_YEAR", "1964")))
    max_year: int = field(default_factory=lambda: int(_env("MAX_YEAR", "2022")))
    min_engine_size: float = field(
        default_factory=lambda: float(_env("MIN_ENGINE_SIZE", "0.8"))
    )
    max_engine_size: float = field(
        default_factory=lambda: float(_env("MAX_ENGINE_SIZE", "9.0"))
    )
    max_mileage: int = field(
        default_factory=lambda: int(_env("MAX_MILEAGE", "1000000"))
    )
    min_price_sar: float = field(
        default_factory=lambda: float(_env("MIN_PRICE_SAR", "5000"))
    )
