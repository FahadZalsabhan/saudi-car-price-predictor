"""The data contract of the service: typed car inputs and prediction outputs."""

from pydantic import BaseModel, Field


class CarFeatures(BaseModel):
    """Input attributes describing a used car in Saudi Arabia."""

    make: str = Field(..., min_length=1, examples=["Toyota"])
    car_type: str = Field(..., min_length=1, examples=["Camry"])
    year: int = Field(..., examples=[2019])
    origin: str = Field(default="Saudi", min_length=1, examples=["Saudi"])
    color: str = Field(default="White", min_length=1, examples=["White"])
    options: str = Field(default="Full", min_length=1, examples=["Full"])
    engine_size: float = Field(..., examples=[2.5])
    fuel_type: str = Field(default="Gas", min_length=1, examples=["Gas"])
    gear_type: str = Field(default="Automatic", min_length=1, examples=["Automatic"])
    mileage: int = Field(..., examples=[65000])
    region: str = Field(default="Riyadh", min_length=1, examples=["Riyadh"])


class PredictionResult(BaseModel):
    """Structured prediction response returned by POST /predict and Gradio UI."""

    request_id: str
    model_id: str
    predicted_price_sar: float
    was_clipped: bool
    latency_ms: float
    input_features: CarFeatures
