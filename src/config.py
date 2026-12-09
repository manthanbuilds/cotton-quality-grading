"""Paths, constants and column definitions."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Point this at your own data folder to use real data:  COTTON_DATA_DIR=data/real
DATA_DIR = Path(os.environ.get("COTTON_DATA_DIR", ROOT / "data" / "synthetic"))
FIG_DIR = ROOT / "reports" / "figures"
PRED_DIR = ROOT / "reports" / "predictions"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

SEED = 42
GRADES = ["A", "B", "C", "D"]  # ordinal: A = best quality, D = lowest
IMG_SIZE = 64

HVI_COLUMNS = [
    "micronaire", "uhml_mm", "strength_gtex", "uniformity_pct",
    "short_fiber_pct", "rd_reflectance", "plus_b_yellowness", "trash_area_pct",
]
HVI_LABELS = {
    "micronaire": "Micronaire",
    "uhml_mm": "Length UHML (mm)",
    "strength_gtex": "Strength (g/tex)",
    "uniformity_pct": "Uniformity (%)",
    "short_fiber_pct": "Short fiber (%)",
    "rd_reflectance": "Rd (brightness)",
    "plus_b_yellowness": "+b (yellowness)",
    "trash_area_pct": "Trash area (%)",
}

# file stem of saved test-set probabilities -> display name (order = table order)
MODEL_NAMES = {
    "hvi_logreg": "HVI only: Logistic Regression",
    "hvi_gb": "HVI only: Gradient Boosting",
    "image_cnn": "Image only: CNN",
    "fusion": "Fusion: CNN + HVI",
}


def ensure_dirs():
    for d in (FIG_DIR, PRED_DIR, MODEL_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
