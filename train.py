"""Train, evaluate, compare, and export the Saudi Used Cars price prediction model.

Implements the exact EDA cleaning, Polynomial Regression (degree=2) pipeline,
prediction clipping (minimum 5,000 SAR), and joblib/JSON exports from
`car_price_model.ipynb`.

Run from D:\\E\\Tuwaiq_project\\Week4:
    uv run python train.py
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Headless rendering for saving PNG charts reliably
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "UsedCarsSA_Clean_EN.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_PATH = MODELS_DIR / "car_price_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
BRAND_MODELS_PATH = MODELS_DIR / "brand_models.json"
REQUIREMENTS_MODEL_PATH = MODELS_DIR / "requirements-model.txt"
LEGACY_PKL_PATH = MODELS_DIR / "car_price_model.pkl"

NUMERICAL_FEATURES = ["Year", "Engine_Size", "Mileage"]
CATEGORICAL_FEATURES = [
    "Make",
    "Type",
    "Origin",
    "Color",
    "Options",
    "Fuel_Type",
    "Gear_Type",
    "Region",
]
FEATURE_COLUMNS = [
    "Make",
    "Type",
    "Year",
    "Origin",
    "Color",
    "Options",
    "Engine_Size",
    "Fuel_Type",
    "Gear_Type",
    "Mileage",
    "Region",
]
TARGET_COLUMN = "Price"
POLYNOMIAL_DEGREE = 2
MINIMUM_PRICE_SAR = 5_000.0
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Apply the exact EDA cleaning rules from car_price_model.ipynb."""
    raw = pd.read_csv(csv_path)
    print(f"Raw dataset shape: {raw.shape}")
    print(f"Duplicates: {int(raw.duplicated().sum())}")
    print(f"Zero prices: {int((raw['Price'] == 0).sum())}")
    print(f"Mileage > 1,000,000: {int((raw['Mileage'] > 1_000_000).sum())}")

    df_clean = raw.copy()
    # 1. Remove duplicate rows
    df_clean = df_clean.drop_duplicates()
    # 2. Remove invalid / negotiable (0 SAR) and suspiciously low prices (< 5,000 SAR)
    df_clean = df_clean[df_clean["Price"] >= MINIMUM_PRICE_SAR]
    # 3. Remove extreme mileage typos (> 1,000,000 km)
    df_clean = df_clean[df_clean["Mileage"] <= 1_000_000]
    # 4. Remove suspiciously low mileage (< 1,000 km) for older cars (Year <= 2015)
    df_clean = df_clean[
        ~((df_clean["Year"] <= 2015) & (df_clean["Mileage"] < 1_000))
    ]
    # 5. Drop Negotiable column (all remaining rows are fixed prices)
    if "Negotiable" in df_clean.columns:
        df_clean = df_clean.drop(columns=["Negotiable"])

    df_clean = df_clean.reset_index(drop=True)
    print(f"Cleaned dataset shape: {df_clean.shape} (removed {len(raw) - len(df_clean)} rows)")
    return df_clean


def build_linear_preprocessor() -> ColumnTransformer:
    """StandardScaler for numeric features + OneHotEncoder for categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_poly_preprocessor(degree: int = POLYNOMIAL_DEGREE) -> ColumnTransformer:
    """PolynomialFeatures + StandardScaler for numeric features + OneHotEncoder."""
    numerical_pipeline = Pipeline(
        steps=[
            ("polynomial", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    n_features: int,
    y_train: pd.Series | None = None,
    y_train_pred: np.ndarray | None = None,
) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - n_features - 1))
    result = {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "Adjusted_R2": round(adj_r2, 4),
    }
    if y_train is not None and y_train_pred is not None:
        result["Train_R2"] = round(float(r2_score(y_train, y_train_pred)), 4)
    return result


def save_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Save Seaborn correlation matrix heatmap for numerical columns."""
    cols = ["Year", "Engine_Size", "Mileage", "Price"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df[cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
    )
    plt.title("Correlation Matrix - Saudi Arabia Used Cars (Cleaned)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_assumptions_plot(
    y_test: pd.Series, y_pred: np.ndarray, model_name: str, out_path: Path
) -> None:
    """Save Actual vs Predicted, Residuals KDE, and Predicted vs Residuals."""
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    line_min = min(float(y_test.min()), float(y_pred.min()))
    line_max = max(float(y_test.max()), float(y_pred.max()))
    axes[0].scatter(y_test, y_pred, alpha=0.35, s=14)
    axes[0].plot([line_min, line_max], [line_min, line_max], "r--", lw=1.5)
    axes[0].set_title(f"Actual vs Predicted ({model_name})")
    axes[0].set_xlabel("Actual Price (SAR)")
    axes[0].set_ylabel("Predicted Price (SAR)")

    sns.kdeplot(residuals, ax=axes[1], fill=True)
    axes[1].axvline(0, color="r", linestyle="--", lw=1.2)
    axes[1].set_title("Residuals Distribution (KDE)")
    axes[1].set_xlabel("Residual (Actual - Predicted)")

    axes[2].scatter(y_pred, residuals, alpha=0.35, s=14)
    axes[2].axhline(0, color="r", linestyle="--", lw=1.2)
    axes[2].set_title("Predicted vs Residuals")
    axes[2].set_xlabel("Predicted Price (SAR)")
    axes[2].set_ylabel("Residuals")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_comparison_plot(results_df: pd.DataFrame, out_path: Path) -> None:
    """Save side-by-side R2 and RMSE bar charts comparing all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(
        data=results_df,
        x="R2",
        y="Model",
        hue="Model",
        legend=False,
        ax=axes[0],
        palette="viridis",
    )
    axes[0].set_title("Model Comparison - Test R2 (Higher is Better)")
    axes[0].set_xlim(min(-0.05, float(results_df["R2"].min()) - 0.05), 1.0)
    for i, val in enumerate(results_df["R2"]):
        axes[0].text(max(val, 0) + 0.015, i, f"{val:.4f}", va="center", fontsize=9)

    sns.barplot(
        data=results_df,
        x="RMSE",
        y="Model",
        hue="Model",
        legend=False,
        ax=axes[1],
        palette="magma",
    )
    axes[1].set_title("Model Comparison - RMSE in SAR (Lower is Better)")
    for i, val in enumerate(results_df["RMSE"]):
        axes[1].text(val + 700, i, f"{val:,.0f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_top_coefficients_plot(model: Pipeline, out_path: Path, top_n: int = 15) -> None:
    """Save bar chart of the top regression coefficients by absolute magnitude."""
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_
    coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefficients})
    coef_df["Abs"] = coef_df["Coefficient"].abs()
    top_df = coef_df.sort_values("Abs", ascending=False).head(top_n)

    plt.figure(figsize=(12, 7))
    sns.barplot(data=top_df, x="Coefficient", y="Feature", color="teal")
    plt.axvline(0, color="black", linestyle="--")
    plt.title(f"Top {top_n} Regression Coefficients (Polynomial Regression deg={POLYNOMIAL_DEGREE})")
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def export_library_versions(out_path: Path) -> dict[str, str]:
    """Write exact model runtime library versions (matching notebook cell 118)."""
    libraries = ["scikit-learn", "numpy", "pandas", "scipy", "joblib"]
    versions: dict[str, str] = {}
    lines: list[str] = []
    for lib in libraries:
        ver = importlib_metadata.version(lib)
        versions[lib] = ver
        lines.append(f"{lib}=={ver}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return versions


def build_metadata(
    df_clean: pd.DataFrame,
    brand_models: dict[str, list[str]],
    final_metrics: dict[str, float],
    comparison_rows: list[dict[str, object]],
    library_versions: dict[str, str],
    negative_count: int,
    below_min_count: int,
    degree_sweep: list[dict[str, object]],
) -> dict[str, object]:
    """Build unified metadata consumed by FastAPI, Gradio UI, and reporting."""
    return {
        "model_id": f"saudi-used-cars-polynomial-deg{POLYNOMIAL_DEGREE}-v1",
        "model_name": "Polynomial Regression",
        "best_model_name": f"Polynomial Regression (degree={POLYNOMIAL_DEGREE}, clipped >= {int(MINIMUM_PRICE_SAR):,} SAR)",
        "version": "1.0.0",
        "polynomial_degree": POLYNOMIAL_DEGREE,
        "minimum_price": MINIMUM_PRICE_SAR,
        "currency": "SAR",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": DATA_PATH.name,
        "rows_after_cleaning": int(len(df_clean)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "features": FEATURE_COLUMNS,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET_COLUMN,
        "clipping_diagnostics": {
            "raw_negative_predictions_on_test": negative_count,
            "raw_predictions_below_min_on_test": below_min_count,
        },
        "metrics": final_metrics,
        "model_comparison": comparison_rows,
        "degree_validation_sweep": degree_sweep,
        "library_versions": library_versions,
        "options": {
            "makes": sorted(brand_models.keys()),
            "make_to_types": brand_models,
            "origins": sorted(df_clean["Origin"].unique().tolist()),
            "colors": sorted(df_clean["Color"].unique().tolist()),
            "car_options": ["Standard", "Semi Full", "Full"],
            "fuel_types": sorted(df_clean["Fuel_Type"].unique().tolist()),
            "gear_types": sorted(df_clean["Gear_Type"].unique().tolist()),
            "regions": sorted(df_clean["Region"].unique().tolist()),
            "year_min": int(df_clean["Year"].min()),
            "year_max": int(df_clean["Year"].max()),
            "engine_min": float(df_clean["Engine_Size"].min()),
            "engine_max": float(df_clean["Engine_Size"].max()),
            "mileage_min": 0,
            "mileage_max": 1_000_000,
        },
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df_clean = load_and_clean_data(DATA_PATH)
    save_heatmap(df_clean, OUTPUTS_DIR / "heatmap.png")

    X = df_clean[FEATURE_COLUMNS]
    y = df_clean[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # Validation split for polynomial degree check (matching notebook cell 96 & 98)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE
    )
    degree_sweep: list[dict[str, object]] = []
    print("\n=== Polynomial Degree Validation Sweep ===")
    for deg in (1, 2, 3, 4, 5):
        sweep_model = Pipeline(
            steps=[
                ("preprocessor", build_poly_preprocessor(degree=deg)),
                ("model", LinearRegression()),
            ]
        )
        sweep_model.fit(X_fit, y_fit)
        val_pred = sweep_model.predict(X_val)
        tr_pred = sweep_model.predict(X_fit)
        row = {
            "degree": deg,
            "train_r2": round(float(r2_score(y_fit, tr_pred)), 4),
            "val_r2": round(float(r2_score(y_val, val_pred)), 4),
            "val_mae": round(float(mean_absolute_error(y_val, val_pred)), 2),
            "val_rmse": round(float(np.sqrt(mean_squared_error(y_val, val_pred))), 2),
        }
        degree_sweep.append(row)
        print(
            f"Degree {deg} | Train R2={row['train_r2']:.4f} | Val R2={row['val_r2']:.4f} "
            f"| Val RMSE={row['val_rmse']:,.0f} SAR | Val MAE={row['val_mae']:,.0f} SAR"
        )

    # Compare all models from the notebook on the exact same train/test split
    lin_preprocessor = build_linear_preprocessor()
    poly_preprocessor = build_poly_preprocessor(degree=POLYNOMIAL_DEGREE)

    candidates: dict[str, object] = {
        "Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline(
            [("preprocessor", clone(lin_preprocessor)), ("model", LinearRegression())]
        ),
        "Ridge (alpha=1.0)": Pipeline(
            [("preprocessor", clone(lin_preprocessor)), ("model", Ridge(alpha=1.0))]
        ),
        "Lasso (alpha=1.0)": Pipeline(
            [
                ("preprocessor", clone(lin_preprocessor)),
                ("model", Lasso(alpha=1.0, max_iter=10_000)),
            ]
        ),
        "ElasticNet (alpha=1.0)": Pipeline(
            [
                ("preprocessor", clone(lin_preprocessor)),
                ("model", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10_000)),
            ]
        ),
        "Polynomial Regression (deg=2, raw)": Pipeline(
            [("preprocessor", clone(poly_preprocessor)), ("model", LinearRegression())]
        ),
    }

    comparison_rows: list[dict[str, object]] = []
    final_model: Pipeline | None = None
    y_test_raw_final: np.ndarray | None = None
    y_train_raw_final: np.ndarray | None = None

    print("\n=== Full Model Evaluation on Test Set ===")
    for name, est in candidates.items():
        est.fit(X_train, y_train)
        y_tr_pred = est.predict(X_train)
        y_te_pred = est.predict(X_test)
        metrics = evaluate_predictions(
            y_test,
            y_te_pred,
            n_features=len(FEATURE_COLUMNS),
            y_train=y_train,
            y_train_pred=y_tr_pred,
        )
        comparison_rows.append({"Model": name, **metrics})
        print(
            f"{name:<36} | Train R2={metrics['Train_R2']:.4f} | Test R2={metrics['R2']:.4f} "
            f"| RMSE={metrics['RMSE']:,.2f} | MAE={metrics['MAE']:,.2f}"
        )
        if name == "Polynomial Regression (deg=2, raw)":
            final_model = est  # type: ignore[assignment]
            y_test_raw_final = y_te_pred
            y_train_raw_final = y_tr_pred

    assert final_model is not None and y_test_raw_final is not None and y_train_raw_final is not None

    # Apply notebook minimum-price clipping (>= 5,000 SAR)
    negative_count = int((y_test_raw_final < 0).sum())
    below_min_count = int((y_test_raw_final < MINIMUM_PRICE_SAR).sum())
    y_test_clipped = np.maximum(MINIMUM_PRICE_SAR, y_test_raw_final)
    y_train_clipped = np.maximum(MINIMUM_PRICE_SAR, y_train_raw_final)

    final_metrics = evaluate_predictions(
        y_test,
        y_test_clipped,
        n_features=len(FEATURE_COLUMNS),
        y_train=y_train,
        y_train_pred=y_train_clipped,
    )
    comparison_rows.append(
        {"Model": "Final Model (Poly deg=2, Clipped)", **final_metrics}
    )
    print(
        f"{'Final Model (Poly deg=2, Clipped)':<36} | Train R2={final_metrics['Train_R2']:.4f} "
        f"| Test R2={final_metrics['R2']:.4f} | RMSE={final_metrics['RMSE']:,.2f} "
        f"| MAE={final_metrics['MAE']:,.2f}"
    )
    print(
        f"Clipping check -> negative raw preds: {negative_count}, "
        f"below {int(MINIMUM_PRICE_SAR):,} SAR: {below_min_count} / {len(y_test_raw_final)}"
    )

    results_df = (
        pd.DataFrame(comparison_rows)
        .sort_values("R2", ascending=False)
        .reset_index(drop=True)
    )
    print("\n=== Model Comparison (Sorted by Test R2) ===")
    print(results_df.to_string(index=False))

    # Save charts
    save_comparison_plot(results_df, OUTPUTS_DIR / "model_comparison.png")
    save_assumptions_plot(
        y_test,
        y_test_clipped,
        f"Polynomial Regression deg={POLYNOMIAL_DEGREE} (Clipped)",
        OUTPUTS_DIR / "residuals.png",
    )
    save_top_coefficients_plot(final_model, OUTPUTS_DIR / "top_coefficients.png")

    # Export brand -> models mapping from X_train (matching notebook cell 122)
    brand_models: dict[str, list[str]] = (
        X_train.groupby("Make")["Type"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    BRAND_MODELS_PATH.write_text(
        json.dumps(brand_models, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save final model with joblib (matching notebook cell 117)
    joblib.dump(final_model, MODEL_PATH)

    # Remove legacy .pkl if present to avoid serving an outdated model
    if LEGACY_PKL_PATH.exists():
        LEGACY_PKL_PATH.unlink()
        print(f"Removed legacy model file: {LEGACY_PKL_PATH}")

    library_versions = export_library_versions(REQUIREMENTS_MODEL_PATH)
    metadata = build_metadata(
        df_clean=df_clean,
        brand_models=brand_models,
        final_metrics=final_metrics,
        comparison_rows=results_df.to_dict(orient="records"),
        library_versions=library_versions,
        negative_count=negative_count,
        below_min_count=below_min_count,
        degree_sweep=degree_sweep,
    )
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Verify reload from joblib immediately
    reloaded = joblib.load(MODEL_PATH)
    sample_raw = float(reloaded.predict(X_test.iloc[:1])[0])
    sample_pred = max(MINIMUM_PRICE_SAR, sample_raw)
    actual_val = float(y_test.iloc[0])

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")
    print(f"Saved brand-models mapping to: {BRAND_MODELS_PATH} ({len(brand_models)} brands)")
    print(f"Saved library versions to: {REQUIREMENTS_MODEL_PATH}")
    print(f"Saved charts to: {OUTPUTS_DIR}")
    print(f"Reload check -> Predicted: {sample_pred:,.0f} SAR | Actual: {actual_val:,.0f} SAR")


if __name__ == "__main__":
    main()
