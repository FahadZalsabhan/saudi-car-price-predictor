# Saudi CarPrice Predictor

[![CI](https://github.com/FahadZalsabhan/saudi-car-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/FahadZalsabhan/saudi-car-price-predictor/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-FF7C00)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end **Machine Learning & Production Web Service** that predicts fair market prices (**SAR**) for used cars in Saudi Arabia using real listings from **Syarah.com**.

Built with a clean layered serving architecture (**FastAPI + Gradio** sharing a single validated `PredictionService` with thread-safe **JSONL** request logging, **X-Request-ID** tracing, and automated **pytest** CI).

> Prefer Arabic? Read the full Arabic walkthrough with key English terms in **[EXPLANATION_AR.md](EXPLANATION_AR.md)**.

---

## Key Results at a Glance

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Final Model** | **Polynomial Regression (`degree=2`)** | `PolynomialFeatures` + `StandardScaler` + `OneHotEncoder` + `LinearRegression` |
| **Test R²** | **`0.8000`** | Up from `0.7265` plain Linear Regression (`Train R² = 0.8429`) |
| **Adjusted R²** | **`0.7978`** | Accounts for all 11 input features |
| **Test MAE** | **`18,566 SAR`** | **62% lower** than Mean Baseline (`49,387 SAR`) |
| **Test RMSE** | **`33,249 SAR`** | Evaluated on dataset keeping luxury cars up to `1.15M SAR` |
| **Post-Processing** | **Floor Clip `>= 5,000 SAR`** | Eliminates 37 negative raw predictions on old high-mileage cars |
| **Inference Latency** | **`~7 ms` (CPU)** | Loaded once at startup via `joblib` + `warm_up()` |
| **Automated Tests** | **`11 passed` (`~0.30s`)** | Dependency-injected `FakePredictor` with GitHub Actions CI |

---

## System Architecture

Offline training and online serving are cleanly decoupled. Both front doors (**Gradio `/ui`** and **FastAPI `POST /predict`**) execute through one shared **`PredictionService`** (**Single Source of Truth**):

```mermaid
flowchart LR
    subgraph Offline["Phase 1: Offline Training"]
        CSV["UsedCarsSA_Clean_EN.csv<br/>(8,035 raw listings)"] --> TRAIN["car_price_model.ipynb<br/>/ train.py"]
        TRAIN --> JOBLIB["models/car_price_model.joblib"]
        TRAIN --> META["models/model_metadata.json<br/>& brand_models.json"]
        TRAIN --> CHARTS["outputs/*.png"]
    end

    subgraph Online["Phase 2: Online Serving (Uvicorn)"]
        USER["Browser User"] --> UI["Gradio UI (/ui)<br/>carprice/ui.py"]
        CLIENT["API Client / Swagger"] --> API["FastAPI (POST /predict)<br/>carprice/api.py + X-Request-ID"]
        UI --> SVC["PredictionService<br/>carprice/service.py"]
        API --> SVC
        SVC --> VAL["Pydantic + Domain Validation<br/>(Year 1964-2022, Mileage <= 1M)"]
        VAL --> PRED["SklearnPredictor<br/>(joblib + Lock + warm_up)"]
        PRED --> CLIP["Prediction Clipping<br/>max(5000, raw_price)"]
        CLIP --> LOG["JsonlLogger<br/>logs/requests.jsonl"]
    end

    JOBLIB -.->|loaded once in lifespan| PRED
    META -.->|dynamic dropdowns| UI
```

---

## Data Cleaning & Exploratory Analysis

Source dataset: **Syarah.com — Saudi Arabia Used Cars** (`UsedCarsSA_Clean_EN.csv`, **8,035 rows × 13 columns**).

| Cleaning Rule | Rows Impacted / Criterion | Why |
| :--- | :--- | :--- |
| Drop duplicates | `3` exact duplicates | Avoid duplicate leakage across splits |
| Valid fixed prices | Keep `Price >= 5,000 SAR` | Removes `2,527` negotiable (`Price = 0`) listings & monthly-installment typos |
| Realistic mileage | Keep `Mileage <= 1,000,000 km` | Removes `43` extreme typos (raw max was `20,000,000 km`) |
| Suspicious old cars | Drop `Year <= 2015` with `Mileage < 1,000 km` | Filters erroneous near-zero odometer entries on older models |
| Drop constant column | Drop `Negotiable` | All retained listings have fixed prices (`False`) |
| **Final Dataset** | **`5,079` clean rows (`2,956` removed)** | Split **80% Train (`4,063`) / 20% Test (`1,016`)**, `random_state=42` |

### Correlation Matrix

![Correlation Heatmap](outputs/heatmap.png)

---

## Model Benchmark (Test Set — 1,016 Unseen Cars)

All models share the exact same train/test split and fit preprocessors strictly inside `Pipeline` on `X_train` to prevent data leakage.

| Model | Train R² | Test R² | Adjusted R² | RMSE (SAR) | MAE (SAR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Final Model (`Poly deg=2, Clipped >= 5,000`)** | **`0.8429`** | **`0.8000`** | **`0.7978`** | **`33,248.65`** | **`18,566.28`** |
| Polynomial Regression (`deg=2, raw`) | `0.8362` | `0.7904` | `0.7881` | `34,038.77` | `19,483.25` |
| Ridge (`alpha=1.0`) | `0.7706` | `0.7423` | `0.7395` | `37,738.04` | `21,275.25` |
| Lasso (`alpha=1.0`) | `0.7830` | `0.7290` | `0.7261` | `38,697.92` | `21,280.82` |
| Linear Regression (`deg=1`) | `0.7834` | `0.7265` | `0.7235` | `38,876.87` | `21,475.54` |
| ElasticNet (`alpha=1.0, l1_ratio=0.5`) | `0.3629` | `0.4316` | `0.4253` | `56,050.91` | `33,766.56` |
| Mean Baseline (`DummyRegressor`) | `0.0000` | `-0.0021` | `-0.0131` | `74,421.34` | `49,387.26` |

> **Why `degree=2`?** A validation sweep across degrees `1–5` showed the largest gain moving from `deg=1` (`Val R² = 0.6616`) to `deg=2` (`Val R² = 0.7496`), while higher degrees gave marginal improvement with greater overfitting and extrapolation risk.

### Model Comparison & Residual Diagnostics

![Model Comparison](outputs/model_comparison.png)

![Residual Diagnostics](outputs/residuals.png)

<details>
<summary>View Top 15 Regression Coefficients</summary>

![Top Coefficients](outputs/top_coefficients.png)

</details>

---

## Engineering Highlights

- **Zero Train/Serve Skew:** `ColumnTransformer` (`PolynomialFeatures`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) and `LinearRegression` are serialized together inside `models/car_price_model.joblib`.
- **Single Source of Truth:** Both the FastAPI REST endpoint (`POST /predict`) and Gradio UI (`/ui`) route through `PredictionService`, keeping validation, clipping, error handling, and logging in one place.
- **Extrapolation Guardrail:** During testing, polynomial degree-2 blew up on out-of-domain mileage (`10,000,000 km` → `~20.1M SAR`). `service.py` enforces strict domain bounds (`Year: 1964–2022`, `Mileage: 0–1,000,000 km`, `Engine_Size: 0.8–9.0 L`) and rejects invalid inputs with **HTTP `400`** before invoking the model.
- **Prediction Clipping:** Negative or unrealistically low raw outputs (e.g., `2006 Nissan Sunny, 380k km`: `-38,911 SAR`) are clipped to **`5,000 SAR`** with `was_clipped: true` surfaced in the response and logs.
- **Protocol-Based Dependency Injection:** `Predictor` (`typing.Protocol`) decouples serving logic from `scikit-learn`. Unit tests inject `FakePredictor`, running all 11 API tests in `~0.30s` without loading model weights.
- **Observability & Concurrency:** `X-Request-ID` middleware propagates/generates safe request IDs; thread-safe `JsonlLogger` writes one structured JSON line per request (`logs/requests.jsonl`); inference uses `threading.Lock` and loads once during FastAPI `lifespan` with `warm_up()`.

---

## Quick Start

### Prerequisites
- Python **3.12** (managed automatically by [`uv`](https://docs.astral.sh/uv/))

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/FahadZalsabhan/saudi-car-price-predictor.git
cd saudi-car-price-predictor
uv sync
```

### 2. Launch the Web Service (FastAPI + Gradio)
The pre-trained pipeline (`models/car_price_model.joblib`) is included so you can run immediately:

```bash
uv run python -m uvicorn carprice.api:create_app_with_ui --factory --port 8000
```

Open in your browser:
- **Gradio Interactive UI:** `http://127.0.0.1:8000/ui`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 3. Optional Commands
```bash
# Quick CLI sanity check on 4 real Saudi car profiles (incl. clipping demo)
uv run python try_predictor.py

# Run automated pytest test suite
uv run python -m pytest -v

# Retrain pipeline from scratch & regenerate models/ and outputs/ charts
uv run python train.py
```

---

## API Reference (`POST /predict`)

### Example Request
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-001" \
  -d '{
    "make": "Toyota",
    "car_type": "Camry",
    "year": 2019,
    "origin": "Saudi",
    "color": "White",
    "options": "Full",
    "engine_size": 2.5,
    "fuel_type": "Gas",
    "gear_type": "Automatic",
    "mileage": 65000,
    "region": "Riyadh"
  }'
```

### Example Response (`200 OK`)
```json
{
  "request_id": "demo-001",
  "model_id": "saudi-used-cars-polynomial-deg2-v1",
  "predicted_price_sar": 101638.45,
  "was_clipped": false,
  "latency_ms": 6.9,
  "input_features": {
    "make": "Toyota",
    "car_type": "Camry",
    "year": 2019,
    "origin": "Saudi",
    "color": "White",
    "options": "Full",
    "engine_size": 2.5,
    "fuel_type": "Gas",
    "gear_type": "Automatic",
    "mileage": 65000,
    "region": "Riyadh"
  }
}
```

### Validation Error Example (`400 Bad Request`)
Sending `"mileage": 10000000` is rejected before inference:
```json
{
  "detail": "Mileage 10,000,000 km must be between 0 and 1,000,000 km."
}
```

---

## Configuration

All settings can be overridden via environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CARPRICE_MODEL_PATH` | `models/car_price_model.joblib` | Path to serialized `scikit-learn` pipeline |
| `CARPRICE_METADATA_PATH` | `models/model_metadata.json` | Model metrics & metadata JSON |
| `CARPRICE_BRAND_MODELS_PATH` | `models/brand_models.json` | `Make -> Types` mapping for Gradio dropdowns |
| `CARPRICE_LOG_PATH` | `logs/requests.jsonl` | Structured JSONL request log path |
| `CARPRICE_MIN_YEAR` / `CARPRICE_MAX_YEAR` | `1964` / `2022` | Allowed vehicle manufacturing year range |
| `CARPRICE_MIN_ENGINE_SIZE` / `CARPRICE_MAX_ENGINE_SIZE` | `0.8` / `9.0` | Allowed engine displacement range (L) |
| `CARPRICE_MAX_MILEAGE` | `1000000` | Maximum allowed odometer reading (km) |
| `CARPRICE_MIN_PRICE_SAR` | `5000` | Minimum predicted price clipping floor (SAR) |

---

## Project Structure

```text
saudi-car-price-predictor/
├── .github/workflows/ci.yml      # GitHub Actions CI (uv + pytest)
├── carprice/                     # Production serving package
│   ├── __init__.py               # Package paths (PROJECT_ROOT, MODELS_DIR)
│   ├── config.py                 # Env-driven Settings dataclass
│   ├── schemas.py                # Pydantic contracts (CarFeatures, PredictionResult)
│   ├── predictors.py             # Predictor Protocol, FakePredictor, SklearnPredictor
│   ├── service.py                # Validation, clipping & logging core service
│   ├── logs.py                   # Thread-safe JSONL logger
│   ├── api.py                    # FastAPI app, X-Request-ID middleware & /ui mount
│   └── ui.py                     # Gradio interface with dynamic Make -> Type dropdowns
├── models/                       # Exported model artifacts
│   ├── car_price_model.joblib    # Serialized Pipeline (12 KB)
│   ├── model_metadata.json       # Metrics, comparison table & UI options
│   ├── brand_models.json         # Valid brand-to-model map (57 brands)
│   └── requirements-model.txt    # Pinned ML runtime library versions
├── outputs/                      # Saved evaluation visualizations
│   ├── heatmap.png
│   ├── model_comparison.png
│   ├── residuals.png
│   └── top_coefficients.png
├── tests/                        # Automated pytest suite
│   ├── conftest.py
│   └── test_api.py
├── car_price_model.ipynb         # Full EDA, cleaning, modeling & export notebook
├── train.py                      # Reproducible CLI training script
├── try_predictor.py              # Quick CLI prediction check on 4 sample cars
├── UsedCarsSA_Clean_EN.csv       # Raw Syarah.com dataset (8,035 listings)
├── EXPLANATION_AR.md             # Full Arabic walkthrough & engineering guide
├── .env.example                  # Sample environment variable overrides
├── pyproject.toml                # Project metadata & dependencies
├── uv.lock                       # Locked reproducible dependency graph
└── LICENSE                       # MIT License
```

---

## Limitations & Future Improvements

- **Market Snapshot:** Training listings reflect the ~2021 Saudi market; predictions should not be used verbatim for post-2022 new vehicle pricing without fresh data.
- **Polynomial Tail Behavior:** Because quadratic terms curve upward near the sparse upper tail (`Mileage > 500,000 km`), the Gradio UI displays an accuracy warning above `500k km` and the API rejects `> 1M km`.
- **Next Steps:** Containerize with Docker, add log-target (`TransformedTargetRegressor`) or tree-based benchmarks (`LightGBM` / `CatBoost`), and schedule periodic retraining with updated market listings.

---

## Dataset Attribution & License

- **Dataset:** [Saudi Arabia Used Cars Dataset](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset) (scraped from Syarah.com, hosted on Kaggle by `turkibintalib`).
- **License:** Released under the [MIT License](LICENSE).
