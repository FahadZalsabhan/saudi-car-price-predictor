"""Quick script: load the locally trained .joblib model and run sample Saudi cars.

Run from D:\\E\\Tuwaiq_project\\Week4:
    uv run python try_predictor.py
"""

import time

from carprice.api import load_real_predictor
from carprice.config import Settings
from carprice.schemas import CarFeatures

SAMPLES = [
    CarFeatures(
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
    ),
    CarFeatures(
        make="Hyundai",
        car_type="Elantra",
        year=2019,
        origin="Saudi",
        color="Silver",
        options="Semi Full",
        engine_size=2.0,
        fuel_type="Gas",
        gear_type="Automatic",
        mileage=45000,
        region="Riyadh",
    ),
    CarFeatures(
        make="Toyota",
        car_type="Land Cruiser",
        year=2018,
        origin="Saudi",
        color="White",
        options="Full",
        engine_size=4.6,
        fuel_type="Gas",
        gear_type="Automatic",
        mileage=95000,
        region="Jeddah",
    ),
    CarFeatures(
        make="Nissan",
        car_type="Sunny",
        year=2006,
        origin="Saudi",
        color="White",
        options="Standard",
        engine_size=1.5,
        fuel_type="Gas",
        gear_type="Manual",
        mileage=380000,
        region="Riyadh",
    ),
]

predictor = load_real_predictor(Settings())
for car in SAMPLES:
    started = time.perf_counter()
    raw = predictor.predict_raw(car)
    price = max(predictor.min_price_sar, raw)
    ms = (time.perf_counter() - started) * 1000
    clipped_tag = f" [clipped from {raw:,.0f}]" if raw < predictor.min_price_sar else ""
    print(
        f"{car.make} {car.car_type} ({car.year}, {car.options}, {car.mileage:,} km) "
        f"-> {price:,.0f} SAR{clipped_tag} ({ms:.1f} ms)"
    )
