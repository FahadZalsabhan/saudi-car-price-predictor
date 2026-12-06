"""Web UI front door: a Gradio page that calls the same PredictionService."""

from __future__ import annotations

import uuid

import gradio as gr
from fastapi import FastAPI

from carprice.config import Settings
from carprice.predictors import (
    DEFAULT_OPTIONS,
    extract_primary_metrics,
    load_model_metadata,
)
from carprice.schemas import CarFeatures
from carprice.service import InputError


def build_ui(app: FastAPI) -> gr.Blocks:
    settings = Settings()
    meta = load_model_metadata(settings.metadata_path, settings.brand_models_path)
    options = meta.get("options", DEFAULT_OPTIONS)
    if not isinstance(options, dict):
        options = DEFAULT_OPTIONS

    makes: list[str] = list(options.get("makes", DEFAULT_OPTIONS["makes"]))
    make_to_types: dict[str, list[str]] = dict(
        options.get("make_to_types", DEFAULT_OPTIONS["make_to_types"])
    )
    default_make = "Toyota" if "Toyota" in makes else makes[0]
    default_types = make_to_types.get(default_make, ["Camry"])
    default_type = "Camry" if "Camry" in default_types else default_types[0]

    origins = list(options.get("origins", DEFAULT_OPTIONS["origins"]))
    colors = list(options.get("colors", DEFAULT_OPTIONS["colors"]))
    car_options = list(options.get("car_options", DEFAULT_OPTIONS["car_options"]))
    fuel_types = list(options.get("fuel_types", DEFAULT_OPTIONS["fuel_types"]))
    gear_types = list(options.get("gear_types", DEFAULT_OPTIONS["gear_types"]))
    regions = list(options.get("regions", DEFAULT_OPTIONS["regions"]))

    metrics = extract_primary_metrics(meta)
    subtitle = (
        f"Model: `Polynomial Regression (degree=2)` | R²: `{metrics['R2']:.4f}` | "
        f"MAE: `{metrics['MAE']:,.0f} SAR` | RMSE: `{metrics['RMSE']:,.0f} SAR`"
        if "R2" in metrics
        else "Model: `Polynomial Regression (degree=2)`"
    )

    def update_types(selected_make: str):
        types = make_to_types.get(selected_make, [])
        return gr.Dropdown(choices=types, value=types[0] if types else "")

    def run(
        make: str,
        car_type: str,
        year: int,
        options_tier: str,
        engine_size: float,
        mileage: int,
        origin: str,
        fuel_type: str,
        gear_type: str,
        color: str,
        region: str,
    ):
        request_id = "ui-" + uuid.uuid4().hex[:12]
        features = CarFeatures(
            make=make,
            car_type=car_type,
            year=int(year),
            origin=origin,
            color=color,
            options=options_tier,
            engine_size=float(engine_size),
            fuel_type=fuel_type,
            gear_type=gear_type,
            mileage=int(mileage),
            region=region,
        )
        try:
            result = app.state.service.predict(features, request_id)
        except InputError as exc:
            raise gr.Error(str(exc)) from exc

        note = ""
        if result.was_clipped:
            note = "\n\n> تم تطبيق الحد الأدنى للسعر (**5,000 ريال**)."
        elif mileage > 500_000:
            note = "\n\n> تنبيه: الممشى أعلى من 500,000 كم يقع عند طرف بيانات التدريب."

        summary = (
            f"### السعر المتوقع: **{result.predicted_price_sar:,.0f} ريال سعودي (SAR)**\n"
            f"زمن التوقع: `{result.latency_ms} ms`{note}"
        )
        return summary, result.model_dump()

    with gr.Blocks(title="Saudi CarPrice") as demo:
        gr.Markdown(f"# Saudi CarPrice\nأدخل مواصفات السيارة لتوقع سعرها بالريال السعودي.\n\n{subtitle}")
        with gr.Row():
            make_in = gr.Dropdown(choices=makes, value=default_make, label="Make (الشركة)")
            type_in = gr.Dropdown(
                choices=default_types, value=default_type, label="Type (الموديل)", allow_custom_value=True
            )
            year_in = gr.Slider(
                minimum=settings.min_year, maximum=settings.max_year, step=1, value=2019, label="Year (السنة)"
            )
        with gr.Row():
            options_in = gr.Radio(choices=car_options, value="Full", label="Options (الفئة)")
            engine_in = gr.Slider(minimum=1.0, maximum=9.0, step=0.1, value=2.5, label="Engine Size L (المكينة)")
            mileage_in = gr.Number(
                value=65000, minimum=0, maximum=settings.max_mileage, precision=0, label="Mileage km (الممشى)"
            )
        with gr.Row():
            origin_in = gr.Dropdown(choices=origins, value="Saudi" if "Saudi" in origins else origins[0], label="Origin (الوارد)")
            fuel_in = gr.Dropdown(choices=fuel_types, value="Gas" if "Gas" in fuel_types else fuel_types[0], label="Fuel Type (الوقود)")
            gear_in = gr.Dropdown(choices=gear_types, value="Automatic" if "Automatic" in gear_types else gear_types[0], label="Gear Type (القير)")
        with gr.Row():
            color_in = gr.Dropdown(choices=colors, value="White" if "White" in colors else colors[0], label="Color (اللون)")
            region_in = gr.Dropdown(choices=regions, value="Riyadh" if "Riyadh" in regions else regions[0], label="Region (المنطقة)")

        button = gr.Button("Predict (توقع السعر)", variant="primary")
        price_out = gr.Markdown(label="Prediction")
        json_out = gr.JSON(label="API response")

        inputs = [
            make_in, type_in, year_in, options_in, engine_in, mileage_in,
            origin_in, fuel_in, gear_in, color_in, region_in,
        ]
        make_in.change(update_types, inputs=make_in, outputs=type_in)
        button.click(run, inputs=inputs, outputs=[price_out, json_out])

        gr.Examples(
            label="Sample Cars (أمثلة جاهزة)",
            examples=[
                ["Toyota", "Camry", 2019, "Full", 2.5, 65000, "Saudi", "Gas", "Automatic", "White", "Riyadh"],
                ["Hyundai", "Elantra", 2019, "Semi Full", 2.0, 45000, "Saudi", "Gas", "Automatic", "Silver", "Riyadh"],
                ["Toyota", "Land Cruiser", 2018, "Full", 4.6, 95000, "Saudi", "Gas", "Automatic", "White", "Jeddah"],
                ["Nissan", "Sunny", 2019, "Standard", 1.5, 72000, "Saudi", "Gas", "Automatic", "Silver", "Dammam"],
            ],
            inputs=inputs,
        )
    return demo
