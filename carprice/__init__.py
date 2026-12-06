"""CarPrice: Saudi Arabia used car price prediction web service.

Built with the same clean production architecture as Week 3 (FastAPI + Gradio
sharing one validated PredictionService + JSONL logging), serving our own locally
trained scikit-learn regression pipeline instead of an external Hugging Face model.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
