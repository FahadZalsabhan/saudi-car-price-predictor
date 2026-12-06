"""HTTP front door: FastAPI routes, request ids and error mapping."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from carprice.config import Settings
from carprice.logs import JsonlLogger
from carprice.predictors import Predictor, SklearnPredictor
from carprice.schemas import CarFeatures, PredictionResult
from carprice.service import (
    InvalidCategory,
    InvalidEngineSize,
    InvalidMileage,
    InvalidYear,
    PredictionService,
)

ERROR_STATUS = {
    InvalidYear: 400,
    InvalidMileage: 400,
    InvalidEngineSize: 400,
    InvalidCategory: 400,
}
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def load_real_predictor(settings: Settings) -> Predictor:
    predictor = SklearnPredictor(
        model_path=settings.model_path,
        metadata_path=settings.metadata_path,
        brand_models_path=settings.brand_models_path,
        min_price_sar=settings.min_price_sar,
    )
    predictor.warm_up()
    print(f"Loaded {predictor.model_id} from {settings.model_path}")
    return predictor


def create_app(
    predictor: Predictor | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Build the app. Tests pass a FakePredictor; production loads the model."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model once at startup, never per request.
        app.state.service = PredictionService(
            predictor or load_real_predictor(settings),
            settings,
            JsonlLogger(settings.log_path),
        )
        yield

    app = FastAPI(title="Saudi CarPrice", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        # Reuse the caller's id when it is safe, so logs can be joined
        # across services; otherwise create a fresh one.
        incoming = request.headers.get("X-Request-ID", "")
        if REQUEST_ID_PATTERN.fullmatch(incoming):
            request_id = incoming
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # A plain "def" route: FastAPI runs it in a worker thread, so model
    # inference does not block the event loop for other requests.
    @app.post("/predict", response_model=PredictionResult)
    def predict(request: Request, features: CarFeatures) -> PredictionResult:
        try:
            return request.app.state.service.predict(
                features, request.state.request_id
            )
        except tuple(ERROR_STATUS) as exc:
            raise HTTPException(ERROR_STATUS[type(exc)], detail=str(exc)) from exc

    return app


def create_app_with_ui() -> FastAPI:
    """The production entry point: API plus the Gradio UI at /ui."""
    import gradio as gr

    from carprice.ui import build_ui

    app = create_app()
    return gr.mount_gradio_app(app, build_ui(app), path="/ui")
